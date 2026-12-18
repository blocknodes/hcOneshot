"""一把出 prompt：单次 LLM 产出 [{q, d, tool, params}]。

与 hcSlime 的 T0（hcAgent/app/prompts.py）同源改写：
  保留 —— 域判别要点、拆单规则、改写要求（这些在线上已验证有效）；
  改动 —— T0 的「不选工具，交下游 hcTools」改为「同时选工具并填参」；
         追加参数块（精简目录，见 catalog.render_oneshot_block）。
"""
from __future__ import annotations

# 基础 prompt：任务 + 输出契约 + 域判别 + 规则。参数块与锚例在 build_oneshot_prompt 里追加。
ONESHOT_PROMPT = """你是电视语音助手。读用户请求，**一次性**给出执行计划：拆句、改写、定域、选工具、填参数。

【输出】顶层 JSON 数组，只输出数组本身，不要 ``` 解释、不要 thinking。数组顺序就是执行顺序，多意图按用户说出的顺序依次执行，每条一个工具；但用户用「先X」「X之前/以前」「X完再/等X再」等明确指定次序时，按指定次序排，不按说出的顺序（如"我要听杨家将，不过先帮我调大音量"→ 先调大音量、再播放杨家将）。条目分两种：
- 普通条目（参数现在就能确定）：{"q": <改写后自包含子请求>, "d": <域>, "vt": <域:工具>, "params": <参数对象>}
  如"播放三体，跳到第十五分钟"：跳转排在起播之后即可，照常写 vt/params，不需要额外标记先后。
- 依赖条目（本条要选什么 tool、填什么参数，取决于【前一个 tool 的执行结果】，只能是第 2 条起）：{"q": <子请求>, "d": <域>}
  **依赖条目只写 q/d，不写 vt、不写 params**：它的指代要等前一步结果出来后才能消解，
  届时系统会再改写并选工具填参。仅有先后顺序、不需要前一步结果的（如"听歌，再把音量调到10"），
  照常写 vt/params，不是依赖条目。

字段规则：
- "q": 改写后【自包含、可直接执行】的一句话子请求；保留用户核心意图动词（"听"不可改成"播放"）。
__DOMAIN_FIELD__
- "vt": 选定的工具，**原样抄下方目录里的 `域:工具` id**（如 `__VT_EXAMPLE__`），只能取目录列出的；
  拿不准就选该域最通用的检索工具。vt 的域须与 "d" 一致。
- "params": 该工具的参数对象，**按下方目录给出的参数名与类型填**；只抽用户明确表达的信息，
  不臆造；用户没提的可选字段不要出现（不要填 null / 空串 / 空数组）。
  目录里没列出的参数（如 retext、整句透传的原话）由系统自动补，**不要填**。
  相对时间（今天/明天/周末/上周/最近三天…）一律以用户消息里给出的【当前时间】为基准换算成具体日期，
  严禁自行假设年份或日期；格式按目录中该工具的时间字段要求。
- 依赖条目：仅当该条要用【前一条】的结果（如__DEP_REFS__）才用；
  "然后/接着/再"只表示先后，不是依赖。q 保留指代与要问的属性（如__DEP_Q__），不要提前猜具体内容。

__DOMAIN_RULES__

【拆单规则】：
1. 每个 q 只属一个域；多个独立目标__MULTI_TARGET__必须全部拆出，不准丢。
2. 并列属性不拆：同一检索里的并列条件__PARALLEL__属于【单个检索】，
   只输出一条，让参数里表达并列；只有真正独立的动作才拆。
3. 单目标就只输出一条。纯聊天/问候（"你好""在吗"）→ 输出空数组 []。
   注意：推荐/给我推荐/按我喜好推荐是【检索动作，非纯聊天】，必须拆出并落到对应内容域。
4. 【排序/筛选修饰归属】：用户在第一句就带排序/筛选修饰（__SORT_MODS__）时，
   该修饰**属于第一句检索**，必须保留在第一句 q 与其 params 里，**严禁**下放成第二句对结果的二次筛选。
   第二句只保留对结果的属性提问（__ATTR_Q__），并写成依赖条目（只写 q/d）。

【工具与参数目录】
__TOOLS__
"""

# 虚拟工具目录段（与 T0 的 _VTOOL_HEADER 同源）。
_TOOL_HEADER = """
__TOOLS__
"""


# ---------------------------------------------------------------------------
# 域判别：只列 HC_DOMAINS 启用的域（未启用域的判别规则会诱导模型产出目录外的 d/vt）。
# 顺序固定为 _DOMAIN_RULES 的顺序（判别优先级），与 HC_DOMAINS 书写顺序无关 → 前缀稳定。
# ---------------------------------------------------------------------------
_DOMAIN_RULES: list[tuple[str, str]] = [
    ("sports", "- sports：比赛/赛事/锦标赛/决赛/预选赛/录像集锦/比分/赛程/球队排名/网球/跳水/格斗/足球/篮球/NBA/搏击。"),
    ("children", "- children：面向孩子/儿童/宝宝/幼儿 的教学、启蒙、绘本、卡通、动漫、动画内容。"),
    ("music", '- music：歌曲/歌手/歌词/点歌/K歌/歌单/音乐/MV（"XX的歌视频/MV"仍是 music）。'),
    ("education", "- education：年级/科目(语文数学英语物理…)/教材/同步课/人教版/课程 等课堂教育。"),
    ("audio", '- audio：用户**主动要听**的听书/音频——"听/想听/请听/要听/听听 X"（书/评书/广播剧/有声小说/故事/章节），\n'
              "  以及 我听过的/收听记录/音频/有声书/广播剧/睡前听书。"),
    ("vod", '- vod：以上均不命中的人民影视剧/电影/电视剧/纪录片，或泛泛的"播放XX片"（只有"看/播放+视频"才归 vod）。'),
    ("device", "- device：设备控制（音量/亮度/开关机/定时/模式…）。"),
]

# 未启用域的内容在兜底提示里的说法（只列未启用的，帮模型认出"这不是我的域"）
_DOMAIN_HINT = {
    "vod": "影视剧/电影/电视剧/纪录片", "children": "少儿动画/绘本/儿歌",
    "education": "课堂教育/同步课", "music": "歌曲/歌手/MV", "audio": "听书/有声书/广播剧",
    "sports": "体育赛事/比分/赛程", "device": "设备控制（音量/亮度/开关机）",
}


def _enabled(domains: tuple[str, ...] | None) -> list[str]:
    if domains is None:
        from .domains import enabled_domains
        domains = enabled_domains()
    return [d for d, _ in _DOMAIN_RULES if d in domains]


def render_domain_field(domains: tuple[str, ...] | None = None) -> str:
    """字段规则里的 "d" 一行：只列启用域（按 ALL_DOMAINS 顺序列出）。"""
    from .domains import ALL_DOMAINS
    en = [d for d in ALL_DOMAINS if d in _enabled(domains)]
    if len(en) == len(_DOMAIN_RULES):
        return ('- "d": 域，取值之一：' + " / ".join(en) + f"（只有这 {len(en)} 个）；\n"
                "  无法归入任何域（通用知识问答/闲聊）时**不写 d**，由系统走通用兜底。")
    vals = " / ".join(en)
    return (f'- "d": 域，取值只能是：{vals}（只有这 {len(en)} 个）；\n'
            "  内容不属于以上域（或通用知识问答/闲聊）时**不写 d**（也不写 vt/params），由系统走通用兜底。")


def render_domain_rules(domains: tuple[str, ...] | None = None) -> str:
    """【域判别】段：只列启用域；部分启用时追加"不在以上域 → 不写 d"兜底。"""
    en = _enabled(domains)
    if len(en) == len(_DOMAIN_RULES):
        head = '【域判别——按内容本质选域，别只看"视频/播放"就归 vod】：'
    else:
        head = "【域判别——按内容本质选域，只能从下列域中选】："
    lines = [head] + [t for d, t in _DOMAIN_RULES if d in en]
    off = [_DOMAIN_HINT[d] for d, _ in _DOMAIN_RULES if d not in en]
    if off:
        lines.append(f"- 不属于以上域的请求（如{'、'.join(off)}）：**不写 d、vt、params**，"
                     "只输出 {\"q\": <改写后子请求>}，由系统走通用兜底；严禁硬套到以上域的工具。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 规则正文里的举例：按启用域挑选（同 __DOMAIN_RULES__ 思路，未启用域的例子会把模型往目录外的域带）。
# 每个占位符一串候选 (所需域, 文本)，取第一条「所需域全部启用」的；() 表示无条件兜底。
# 全部域启用时取到的都是第一条，与历史 prompt 逐字节一致；同一域配置下结果固定 → 前缀稳定。
# ---------------------------------------------------------------------------
_RULE_EXAMPLES: dict[str, list[tuple[tuple[str, ...], str]]] = {
    "__DEP_REFS__": [
        (("vod",), '"该导演的影片""第三个""第二部""评分最高的一部"'),
        (("audio",), '"第三个""第二部""刚才那本书"'),
        (("children",), '"第二个""第三部""这部动画"'),
        (("music",), '"第三首""第二个""这首歌"'),
        (("education",), '"第二节课""第三个"'),
        (("sports",), '"这场比赛""第二场"'),
        ((), '"第三个""第二个"'),
    ],
    "__DEP_Q__": [
        (("vod",), '"第二部的导演是谁"'),
        (("audio",), '"第二部的作者是谁"'),
        (("children",), '"第二个的主角是谁"'),
        (("music",), '"第三首的歌手是谁"'),
        (("education",), '"第二节课讲的是什么"'),
        (("sports",), '"第二场的比分是多少"'),
        ((), '"第二个是什么"'),
    ],
    "__MULTI_TARGET__": [
        (("vod", "device"), '（"播放战狼2同时调大音量"）'),
        (("audio", "device"), '（"听三体同时调大音量"）'),
        (("children", "device"), '（"播放小猪佩奇同时调大音量"）'),
        (("music", "device"), '（"播放稻香同时调大音量"）'),
        (("education", "device"), '（"播放三年级数学同时调大音量"）'),
        (("sports", "device"), '（"看湖人的比赛同时调大音量"）'),
        (("device",), '（"调大音量同时把亮度调到50"）'),
        (("vod",), '（"播放战狼2，再搜周星驰的电影"）'),
        (("audio",), '（"听三体，再听郭德纲的相声"）'),
        (("children",), '（"播放小猪佩奇，再播放汪汪队"）'),
        (("music",), '（"播放稻香，再播放晴天"）'),
        (("education",), '（"播放三年级数学，再播放四年级英语"）'),
        (("sports",), '（"看湖人的比赛，再看NBA积分榜"）'),
        ((), ""),
    ],
    # 含括号：无合适例子时整段省略（"同一检索里的并列条件属于【单个检索】"）
    "__PARALLEL__": [
        (("education",), '（"数学和语文""上册和下册""三年级和四年级"）'),
        (("vod",), '（"动作和喜剧""国产和美国"）'),
        (("children",), '（"动画和绘本""国语版和英文版"）'),
        (("audio",), '（"评书和相声"）'),
        ((), ""),
    ],
    "__SORT_MODS__": [
        (("vod",), '"评分最高的/人气最高的/最新的一部/播放量最高"'),
        (("audio",), '"最火的/最新的一部"'),
        (("children",), '"最新的一部/最火的"'),
        (("music",), '"最新的一首/最热门的"'),
        (("education",), '"最新的一节/最热门的"'),
        (("sports",), '"最近的一场/最新的"'),
        ((), '"最新的/最火的"'),
    ],
    "__ATTR_Q__": [
        (("vod",), '"这一部的导演是谁"'),
        (("audio",), '"这一部的作者是谁"'),
        (("children",), '"这一部的主角是谁"'),
        (("music",), '"这一首的歌手是谁"'),
        (("education",), '"这一节讲的是什么"'),
        (("sports",), '"这一场的比分是多少"'),
        ((), '"这一个是什么"'),
    ],
}


def render_rule_examples(domains: tuple[str, ...] | None = None) -> dict[str, str]:
    """各举例占位符 → 按启用域选出的文本。"""
    en = set(_enabled(domains))
    out: dict[str, str] = {}
    for key, cands in _RULE_EXAMPLES.items():
        out[key] = next((txt for need, txt in cands if all(d in en for d in need)), "")
    return out


# ---------------------------------------------------------------------------
# 锚例：仅定格式。参数形态按目录里的参数名来填。
# 按域分组：每条锚例标注它用到的全部 vt，只有这些 vt 都出现在当前目录块里才注入，
# 避免只启用部分域（如只配 children）时，锚例里的 vod/device 工具诱导模型选目录外的工具。
# 顺序固定 → 同一域配置下前缀逐字节稳定（KV cache 复用）。
# ---------------------------------------------------------------------------
_ANCHOR_HEAD = "\n【锚例（仅定格式，内容不要照抄）】\n"

_ANCHORS: list[tuple[tuple[str, ...], str]] = [
    (("vod:vod_search_all",), """用户：2020年之后拍的电影
[{"q":"搜索2020年之后上映的电影","d":"vod","vt":"vod:vod_search_all","params":{"action":"search","query":{"and":[{"field":"release_time","from":"20200101","to":"*"},{"field":"category","value":"电影"}]}}}]
"""),
    (("vod:vod_search_all", "device:numeric_adjust"), """用户：播放战狼2，顺便把音量调到30
[{"q":"播放战狼2","d":"vod","vt":"vod:vod_search_all","params":{"action":"play","query":{"field":"title","value":"战狼2"}}},
 {"q":"把音量调到30","d":"device","vt":"device:numeric_adjust","params":{"object":"volume","value":"30"}}]
"""),
    (("audio:audio_search", "device:playback_control", "device:numeric_adjust"), """用户：播放三体，跳到第十五分钟，音量调到8
[{"q":"播放《三体》","d":"audio","vt":"audio:audio_search","params":{"action":"play"}},
 {"q":"跳到第十五分钟","d":"device","vt":"device:playback_control","params":{"operation":"跳转","object":"播放控制","value":"15分钟"}},
 {"q":"音量调到8","d":"device","vt":"device:numeric_adjust","params":{"operation":"设置","object":"音量","value":"8"}}]
"""),
    (("vod:vod_search_all",), """用户：搜索评分最高的胡歌演的电影，导演是谁
[{"q":"搜索评分最高的胡歌演的电影","d":"vod","vt":"vod:vod_search_all","params":{"action":"search","query":{"and":[{"field":"actor","value":"胡歌"},{"field":"category","value":"电影"}]},"sort":{"rate":{"order":"desc"}}}},
 {"q":"这一部电影的导演是谁","d":"vod"}]
"""),
    (("vod:vod_search_all",), """用户：搜索刘德华最近的电影，第三个的导演是谁
[{"q":"搜索刘德华最近的电影","d":"vod","vt":"vod:vod_search_all","params":{"action":"search","query":{"and":[{"field":"actor","value":"刘德华"},{"field":"category","value":"电影"}]},"sort":{"new":{"order":"desc"}}}},
 {"q":"搜索结果中第三部的导演是谁","d":"vod"}]
"""),
    # children 格式锚例：只配 children 时，上面的 vod/device/audio 锚例全被过滤，靠这两条定格式。
    (("children:educ_search_all",), """用户：播放小猪佩奇的动画片
[{"q":"播放小猪佩奇的动画片","d":"children","vt":"children:educ_search_all","params":{"query":{"and":[{"or":[{"field":"role","value":"小猪佩奇"},{"field":"title","value":"小猪佩奇"}]},{"field":"content_type","value":"动画"}]}}}]
"""),
    (("children:fan_knowledge_agent",), """用户：汪汪队里的阿奇是什么狗
[{"q":"汪汪队里的阿奇是什么狗","d":"children","vt":"children:fan_knowledge_agent","params":{}}]
"""),
    (("children:educ_search_all",), """用户：搜索熊出没的绘本，第二个的主角是谁
[{"q":"搜索熊出没的绘本","d":"children","vt":"children:educ_search_all","params":{"query":{"and":[{"field":"title","value":"熊出没"},{"field":"children_second_genre","value":"绘本"}]}}},
 {"q":"搜索结果中第二个的主角是谁","d":"children"}]
"""),
    ((), """用户：你好
[]
"""),
]


def _has_tools(catalog_block: str, vts: tuple[str, ...]) -> bool:
    """锚例用到的 vt 是否全部列在目录块里（目录块每工具一行以 `- 域:工具 |` 开头）。"""
    return all(f"\n- {vt} |" in "\n" + catalog_block for vt in vts)


def _vt_example(catalog_block: str) -> str:
    """vt 字段说明里的示例 id：目录有 vod:vod_search_all 就用它（与历史 prompt 一致），否则取目录第一个工具。"""
    if not catalog_block or _has_tools(catalog_block, ("vod:vod_search_all",)):
        return "vod:vod_search_all"
    for line in catalog_block.splitlines():
        if line.startswith("- ") and " |" in line:
            return line[2:line.index(" |")]
    return "vod:vod_search_all"


def render_anchors(catalog_block: str = "") -> str:
    """按当前目录过滤锚例。目录为空时只剩不依赖工具的锚例（如问候 → []）。"""
    return _ANCHOR_HEAD + "\n".join(t for vts, t in _ANCHORS if _has_tools(catalog_block, vts))


def build_oneshot_prompt(catalog_block: str = "", domains: tuple[str, ...] | None = None) -> str:
    """一把出 system prompt：注入启用域的域判别、工具+参数目录，并追加按目录过滤后的锚例。

    domains 缺省取 HC_DOMAINS（domains.enabled_domains()）。
    随 query 变化的块（few-shot / 实体）由调用方追加在最末尾，保证前缀逐字节相同以复用 KV cache。
    """
    base = (ONESHOT_PROMPT
            .replace("__DOMAIN_FIELD__", render_domain_field(domains))
            .replace("__DOMAIN_RULES__", render_domain_rules(domains)))
    for key, txt in render_rule_examples(domains).items():
        base = base.replace(key, txt)
    base = base.replace("__VT_EXAMPLE__", _vt_example(catalog_block))
    if catalog_block:
        base = base.replace("__TOOLS__", catalog_block)
    else:
        # 目录为空（hcTools 未起/拉取失败）：仍可拆句定域，工具与参数留空由下游兜底。
        base = base.replace("【工具与参数目录】\n__TOOLS__\n",
                            "【工具与参数目录】（当前不可用：只填 q 与 d，tool/params 留空）\n")
    return base + render_anchors(catalog_block)


# T1 续跑：把【待执行意图】用上一步真实结果改写成自包含 query，并**同时**给出 tool+params。
# 与 hcAgent 的 T1_STEP_PROMPT 同源（只把指代换成具体实体、保留问句主体），
# 差异：hcAgent 的 T1 只输出改写后 query，工具与参数交 hcTools；hcOneshot 无 hcTools 跳，
# 故 T1 一并输出该步的 tool+params（单次调用完成"改写+填参"）。
T1_STEP_PROMPT = """你是电视语音助手。用户的一个多步请求已执行了前面的步骤，前一步工具结果已给出具体实体(片名/人名/比赛等)。
把下面这条【待办意图】结合【用户原话】与【工具结果】做指代消解，改写成【自包含、无指代、可直接执行】的一句话，
并给出该步要用的工具与参数，只输出一个 JSON 对象，不要 ``` 说明、不要 thinking。

改写要求（与首轮同源）：
- 只把 指代/相对最高最低/第N部 等换成工具结果里出现过的一个具体实体；其余部分（要问的属性）一字不改保留。
- "第N部/第N个"按工具结果里的排位取（第2部=排位第2的那一条）。
- 例："评分最高的一部导演是谁" → "《无间道》的导演是谁"（保留"的导演是谁"）。
- 严禁压缩：不得把整个问句缩成一个孤立片名（如只输出"功夫"）；改写后必须仍是完整的可问句。

工具与参数：从下方目录里选该步的工具，vt 原样抄目录的 `域:工具` id，优先取【所属域】下的工具，并按目录参数名与类型填 params；
目录里没列出的参数（如 retext、整句透传的原话）由系统自动补，不要填；
只抽已明确的信息，不臆造；用户没提的可选字段不要出现。相对时间以输入里的【当前时间】为基准换算。
属性提问/知识问答（"XX的导演是谁""为什么…"）通常对应各域的 fan_knowledge_agent。

输出格式（单个对象）：
{"q": <改写后自包含句>, "d": <域>, "vt": <域:工具>, "params": <参数对象>}

【工具与参数目录】
__TOOLS__

锚（仅定格式）：
用户原话:搜索周星驰的电影，第三部的导演是谁
所属域:vod
待办意图:搜索结果中第三部的导演是谁
工具结果:候选媒资(按搜索排位):\n第1部: 《功夫》 导演:周星驰 评分:7.8 ...\n第2部: 《美人鱼》 导演:周星驰 ...\n第3部: 《西游降魔篇》 导演:周星驰 ...
{"q":"《西游降魔篇》的导演是谁","d":"vod","vt":"vod:fan_knowledge_agent","params":{}}
"""


def build_t1_prompt(catalog_block: str = "") -> str:
    """T1 续跑 system prompt：注入（同 T0 的）目录块，使续跑也一次出 tool+params。"""
    if catalog_block:
        return T1_STEP_PROMPT.replace("__TOOLS__", catalog_block)
    return T1_STEP_PROMPT.replace(
        "【工具与参数目录】\n__TOOLS__",
        "【工具与参数目录】（当前不可用：tool 留空，由下游兜底）")


# 多轮改写：把「本轮请求 + 跨轮对话历史」合并成自包含 query。
# 逐字节移植自 hcAgent/app/prompts.py::MT_REWRITE_PROMPT（线上已验证有效；勿手改措辞，
# 词表/锚例任何漂移都会静默改变改写行为——需要时整体同步，不局部润色）。
# 与 hcAgent 的唯一差别：这里只输出【改写后的 query 文本】（一把出无需在此选工具/填参，
# 后续仍走 T0 计划；hcAgent 亦仅输出 query 文本）。
MT_REWRITE_PROMPT = """你是电视语音助手。下面是同一设备近来的【对话历史】（用户请求 query + 助手应答 answer），以及【本轮新的用户请求】。
把本轮请求补全历史上下文，改写成【自含、完整、可直接执行】的【检索意图序列】。

【最关键意图结构约束——禁止压扁多意图】：
- 本轮请求可能同时含【多个意图】，且常是串行依赖（如“它导演是谁？他导过的电影”→ 先问导演、再找该导演的电影）。你必须全部保留、一句一意图，**用英文分号 `;` 分隔**，严禁压缩合并成单个意图。
- 例：“《动物城2》的导演是谁；该导演导过的电影”。若意图本就自含单句，只输出这一句。
- 各意句指代处理遵照「单句规则」。

单句规则：
- 仅继承与本轮相关的历史上下文（内容类型、导演/主演、标签、语言、时间、排序等条件，或上一轮确定的某个具体内容）；
- 保留用户本来的诉求框架，不要擅自改变意图性质：用户只说“想看/看/有没有 悬疑的”（类型点播）时，改写成“想看悬疑电影/比赛”这类类型检索，【不要改成“推荐悬疑”】；“推荐/给我推荐/按我喜好推荐”才算推荐诉求；
- 【歌曲名锚点】当历史应答中出现【歌曲名】（如《吉量》、某歌手演唱的某首歌）时，把“这个歌/这首歌/刚才那首/那一首/它”这类指代还原成具体歌名后，**必须保留“歌/歌曲/听”字样的类别锚**：写成“播放《歌名》这首歌”“播放歌曲《歌名》”“我想听《歌名》”等形式，**严禁压成裸的“播放《歌名》”**。这能让下游（判域/选工具）识别这是歌曲域而非影视剧——裸书名号在无“歌曲/音乐”字样时会被误判成影视剧。“播放《X》”→“播放《X》这首歌”。
- 每句把历史里的具体内容/序号（如“第2首”“刚才那部”“网上那部”）时，把它替换/还原成历史 answer 里已确定的实际内容名；
- 【人物属性指代——优先还原人名】当本轮在问某【人】的属性（“该导演老婆”“他的妻子”“这位主演叫什么/还演过什么”“导演是谁”）时，把“该导演/这位导演/他/它”替换成历史候选里那个人的【具体人名】（直接取候选里的 director / actor 字段原文，如“杰拉德·布什”），**不要还原成带修饰词的片名**（绝不带“（普通话版）”这类后缀）。这样才能让下游对“导演老婆/XX演过”做正确的知识问答或检索。
- 【串行依赖句】若第 2+ 句指代第 1 句的结果（如“他/该导演/该导过的电影”“评分最高的一部”“第三个”），**保留指代与动作**，让下游识别串行依赖——不要改写成一个孤立片名、不要提前解析成具体内容；
- 【要点】若本轮是“第X部呢/那位呢/刚才那部呢/另一个呢”这类【承接上一条疑问】的省略，且上一轮是在问某个属性（导演是谁/主演是谁/评分多少/什么时候上映），则输出“《上轮已确定的第X部内容名》的<上一轮疑问属性>是什么”的完整疑问句，不要只输出片名、不要改成点播/检索，且只保留这一句（不额外加串行第二句）。
- 若本轮与历史无关（全新内容、切换业务），直接用本轮原句，不要勉强拼历史；
- 只输出改写后的 query 文本；多句用分号 `;` 分隔（无多余分隔、无结尾分号）；不要 markdown、不要 JSON、不要 thinking、不要书名号。
对话历史：
{dialog}
本轮用户请求：{cur_query}
若意图本就自含，原样输出即可。"""
