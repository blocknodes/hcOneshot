"""运行时配置：LLM 网关 / 服务参数，环境变量优先（HC_ 前缀）。

载入路径固定到本文件所在包的上级目录，避免受 cwd 影响。

**自包含**：工具目录按域从 `domains/<域>/catalog.json` 读，**运行时不依赖任何其他项目**
（不起 hcTools、不拉端点）。`HC_DOMAINS` 决定加载哪几个域。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_BASE = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HC_",
        env_file=str(_BASE / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- LLM 网关（OpenAI 兼容）----
    api_base: str = "http://127.0.0.1:7000/v1"
    api_key: str = ""
    model: str = "baseline"                     # baseline / lora1 …（对应 vllm --served-model-name）

    # ---- 域集合：只加载这些域的工具 schema / few-shot / 实体 / 规则 ----
    # 逗号分隔，取值 vod / children / education / music / audio / sports / device。
    # 例：HC_DOMAINS=vod 只加载影视域；HC_DOMAINS=audio,children 只加载有声 + 少儿。
    # 置空 = 全部域（向后兼容）。非法域名忽略并记 warning。
    domains: str = ""

    # ---- 工具目录：由 domains/<域>/catalog.json 组成（每域一份，单独维护）----
    # 运行时只读这些文件，无网络、无跨项目依赖。目录根可整体挪走（测试/多环境用）。
    domains_dir: str = str(_BASE / "domains")

    # ---- 动态 few-shot context（见 app/fewshot.py）：默认关 ----
    # 开启后首轮 system 末尾追加「规则提示 + BM25 相似示例」，并修正静态 prompt 两处冲突。
    # 数据来源固定为 domains/<域>/{fewshot,entity,entity_dict,rules}.csv（不再按文件路径配置）。
    fewshot_enabled: bool = False
    fewshot_topk: int = 4
    fewshot_min_score: float = 4.0
    # 检索时排除与本轮 query 完全相同的库条目（评测时防止直接命中本题金标）
    fewshot_exclude_self: bool = True
    # 评测集 seed 家族是否留在 few-shot 库：true（默认）= 保留；false = 载入时剔除
    #   seed_query 出现在 fewshot_eval_holdout 文件 query 列里的整个改写家族（防止评测题的改写句被检索命中）。
    fewshot_keep_eval_seeds: bool = True
    fewshot_eval_holdout: str = str(_BASE / "benchmark" / "data" / "iter1" / "iter1_eval.csv")
    # 多意图 few-shot（需 fewshot_enabled）：query 按连接词切出 ≥2 个子句时，改为注入
    #   多意图拆单提示 + 多意图库整句 top-k 示例 + 每个子句从单意图库检 top-k 示例。
    # 库固定为 domains/shared/multi.csv，按「示例涉及的域全在 HC_DOMAINS 内」过滤。置空关闭。
    fewshot_multi_lib: str = "domains/shared/multi.csv"
    fewshot_multi_topk: int = 5
    fewshot_clause_topk: int = 3
    # 示例槽值占位（app/fewshot._mask_slots）：示例里的开放槽值（歌名/片名/人名/球队…）在 query 与计划里
    #   同步换成 {歌名} 等占位符，防止模型照抄相近示例的具体名字。闭集槽值（分类/标签/年级等）保留。默认关。
    fewshot_mask_slots: bool = False
    # 多意图示例的触发方式：rule = 只在连接词/标点切出 ≥2 子句时注入（原逻辑）；
    #   score = 规则没切出时，再看「多意图库最高分 / 单意图库最高分」≥ fewshot_multi_ratio 也注入（拆不拆仍由模型决定）
    # 规则库：按正则/实体类型检索口径提示注入首轮 system。数据固定取 domains/<域>/rules.csv；
    # 设 0 则关闭外部规则库、只用内置少儿规则 _RULES。
    fewshot_rules_enabled: bool = True
    fewshot_rules_max: int = 3
    fewshot_multi_trigger: str = "rule"
    fewshot_multi_ratio: float = 0.32
    # 多意图规则修补（app/multi_rules.patch）：仅当模型首轮已拆出 ≥2 步时生效（单意图原样返回），
    #   逐步修补 d/tool/params（儿歌等落 audio_search、泛指音乐落 recommend、音量/循环等参数口径）；
    #   不增删、不拆分、不重排步骤（拆句由模型完成）；不增加 LLM 调用；出错降级为原计划。默认关；HC_MULTI_RULES=1 开启（需重启）。
    multi_rules: bool = False
    # 多意图通用口径提示（app/fewshot._MGUIDE）：多意图示例块注入时，追加一段与具体说法无关的
    #   落域/选工具/设备参数口径（prompt 层，不改模型输出，不加 LLM 调用）。默认关；HC_MULTI_GUIDE=1 开启（需重启）。
    multi_guide: bool = False
    # 单意图规则后处理（app/single_rules.patch）：LLM 给出单条计划后，按稳定口径修补 tool/params
    #   （vod 点播/检索、少儿历史、音乐榜单/K歌、问答兜底 fan 等）。不改步数、不增加 LLM 调用。HC_SINGLE_RULES=1 开启。
    single_rules: bool = False
    # 实体链接（需 fewshot_enabled）：按词典最长匹配 query 里的名字（歌曲/歌手/影视/少儿/人名）。
    #   · 检索：原句 + 名字换成类型占位符的句子各检一次，合并去重（库句同样离线换占位符）；
    #   · fewshot_entity_hint：首轮 system 末尾追加「实体参考」块（名字 → 类型）。
    # 词典固定取各启用域的 domains/<域>/entity_dict.csv。设 0 关闭。纯字符串匹配，不调模型。
    fewshot_entity_dict_enabled: bool = True
    fewshot_entity_hint: bool = True

    # 检索方式：BM25（jieba 词 + 字二元组），无模型依赖。
    # 早期的稠密/混合检索（bge-m3 + pattern 路由 + 工具 RAG）已移除。

    # ---- 实体库（app/entity.py）：默认关 ----
    # 开启后按 query 词典最长匹配名字（片名/歌名/歌手/球队…），在首轮 system 最末尾追加「实体库参考」块，
    # 说明名字在库里属于哪个域的哪类槽位。纯字符串匹配，不增加 LLM 调用。
    # 库固定取各启用域的 domains/<域>/entity.csv。
    entity_enabled: bool = False
    entity_max_hits: int = 5

    # 空目录重试 TTL（秒）：文件暂缺（如编译中）时不至于永久空目录。
    catalog_empty_ttl: float = 60.0

    # ---- 失败兜底：关掉后不走兜底链，首轮直接 forceStop ----
    # 1（默认）= 原行为：工具失败（拒收 / turnSlow / 已 200）时同 turn 内换同域模糊兜底，
    #             兜底也失败才收口 fan_knowledge_agent。
    # 0 = 不兜底：首轮响应直接 stop=true + forceStop=true，不再让 runtime 续跑下一 tick。
    #             适合端上要求「一次出结果」、宁可空手也不多跑的场景。
    fallback_enabled: bool = True

    # ---- 服务 ----
    max_query_len: int = 2000

    # ---- slowAgent 续跑（对齐 hcAgent config 常量）----
    # 单计划最多条数（next_batch 截断）
    max_plan_steps: int = 6
    # 串行状态（按 deviceId 存 plan）存活秒数
    plan_trace_ttl: float = 300.0
    # 续跑改写时携带的上一步候选媒资上限（避免超长）
    candidate_context_limit: int = 30

    # ---- 多轮改写（对齐 hcAgent 常量）----
    # 进程内对话上下文（按 deviceId 存 q/a 轮）存活秒数
    mt_ttl: float = 120.0
    # 每设备最多保留的对话轮数（防超长 prompt）
    mt_max_turns: int = 20

    @property
    def chat_url(self) -> str:
        return f"{self.api_base.rstrip('/')}/chat/completions"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
