"""动态 few-shot context（实验移植自 experiments/retrieval：L1 关键词规则 + L3 BM25 相似示例）。

开关 HC_FEWSHOT_ENABLED（默认关）。开启后首轮 system prompt 末尾追加：
  1. 规则提示：query 命中模式（目前只有少儿检索口径）→ 注入标注口径；
  2. 相似示例：按关键词 BM25（jieba 词 + 字二元组）从标注库检索 top-k，渲染成 few-shot。
同时修正静态 prompt 里与金标冲突的两处（设备锚例、「拿不准选通用检索」）。

标注库 CSV 列：domain,query,tool,tool_param[,seed_query]（domain 为评测域名 vod/educ/edu/...）。
确定性：同一 query + 同一库 → 同一文本。失败（库缺失/坏行）一律降级为空块，不影响主干。
"""
from __future__ import annotations

import collections
import contextvars
import csv
import datetime
import json
import logging
import math
import re
import threading
from typing import Any
from pathlib import Path

from .config import _BASE, get_settings
from . import domains

logger = logging.getLogger("hcOneshot.fewshot")

_DOMAIN = {"vod": "vod", "educ": "children", "edu": "education", "music": "music",
           "audio": "audio", "sports": "sports", "tv_control": "device"}
_DOMAIN |= {v: v for v in _DOMAIN.values()}
_TOOL_ALIAS = {"vod_search": "vod_search_all", "educ_search": "educ_search_all",
               "educ_relate_recommend": "educ_relate_search",
               "sports_match_data_search": "sports_rank_search"}

# ---------------------------------------------------------------------------
# 静态 prompt 修正
# ---------------------------------------------------------------------------
_STATIC_FIXES = [
    ('"params":{"object":"volume","value":"30"}',
     '"params":{"operation":"设置","object":"音量","value":"30"}'),
    ("  拿不准就选该域最通用的检索工具。vt 的域须与 \"d\" 一致。",
     "  vt 的域须与 \"d\" 一致。检索类工具在 search 与 fuzzy 之间按各工具描述的适用场景区分。"),
]


def fix_static(prompt: str) -> str:
    for old, new in _STATIC_FIXES:
        prompt = prompt.replace(old, new)
    return prompt


# ---------------------------------------------------------------------------
# L1 规则
# ---------------------------------------------------------------------------
_KID = (r"少儿|儿童|孩子|宝宝|宝贝|幼儿|小朋友|早教|启蒙|儿歌|绘本|动画|动漫|卡通|童话|"
        r"汪汪队|佩奇|熊出没|喜羊羊|超级飞侠|奥特曼|贝瓦|宝宝巴士|巧虎|海底小纵队|猪猪侠|小马宝莉|"
        r"迪迦|葫芦娃|托马斯|布鲁伊|巴巴爸爸|小猪|艾莎|冰雪奇缘|芭比|变形警车")

_RULES = [
    {"id": "children_search", "match": [_KID], "exclude": [],
     "text": """【口径提示：少儿检索（children:educ_search_all / educ_relate_search）】
- 参数只有 query（及可选 sort）：不要加 action；不要加 sort（即使用户说最火/最新/热门/继续播放）。
- content_type 只在用户明确说了「动画/动画片/卡通」时才加，且只填一个值（动画/动画片→"动画"，卡通→"卡通"），
  不要用 values/or 展开；只说片名时不要补 content_type。
- 用户说「动漫」→ {"field":"children_second_genre","value":"动漫"}，不用 content_type。
- 「XX年以后/之后/至今」→ release_time 的 to 填【当前时间】当天日期（yyyyMMdd），不填 "*"。
- language 按用户说法：说「XX版」→ 国语版/英文版/日语版（中文版→国语版，英语版→英文版，日文版→日语版）；
  只说「英语/日语」→ 英语/日语。排除语言（「不要英语的」）用 {"not":{"field":"language","value":"英语"}}。
- title 只填作品名本身，去掉「的视频/的故事/全屏播放/开始/所有」等动作或修饰词；不要擅自补全或改写片名。
- 只报一个角色名（光头强、小丸子、jojo 等可能是角色也可能是片名）→ {"or":[{"field":"role",...},{"field":"title",...}]}。
- 不要使用目录里没有的字段（如 rate、channel、is_over）；用户的评分/频道条件无对应字段就不传。
例：2023年以后的动画片 → {"query":{"and":[{"field":"content_type","value":"动画"},{"field":"release_time","from":"20230101","to":"<当前日期>"}]}}
例：播放彼得兔 → {"query":{"field":"title","value":"彼得兔"}}"""},
]


_RLIB: list[dict] | None = None
_RLIB_PATH = ""


def _rule_lib() -> list[dict] | None:
    """规则库：合并各启用域的 domains/<域>/rules.csv（列 id,domain,priority,match,require,exclude,entity,text[,state]）。

    关闭（HC_FEWSHOT_RULES_ENABLED=0）或一行都没读到 → None，调用方退回内置 _RULES。
    """
    global _RLIB, _RLIB_PATH
    if not get_settings().fewshot_rules_enabled:
        return None
    paths = domains.enabled_paths("rules.csv")
    if not paths:
        return None
    s = get_settings()
    key = ",".join(str(p) for p in paths) + f"|keep_eval={s.fewshot_keep_eval_seeds}|{s.fewshot_eval_holdout}"
    with _LOCK:
        if _RLIB is None or _RLIB_PATH != key:
            try:
                rows = []
                for path in paths:
                    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
                        rows.append({"id": r["id"], "priority": int(r.get("priority") or 9),
                                     "match": re.compile(r["match"]) if r.get("match") else None,
                                     "require": re.compile(r["require"]) if r.get("require") else None,
                                     "exclude": re.compile(r["exclude"]) if r.get("exclude") else None,
                                     "entity": {t for t in (r.get("entity") or "").split("|") if t},
                                     "state": _parse_rule_state(r.get("state") or ""),
                                     "text": r["text"].strip()})
                _RLIB, _RLIB_PATH = sorted(rows, key=lambda x: x["priority"]), key
                logger.info("规则库载入：%s（%d 条）", key, len(rows))
            except (OSError, csv.Error, re.error, KeyError) as exc:
                logger.warning("规则库载入失败（退回内置规则）：%s", exc)
                return None
    return _RLIB


# 终端状态（data.state，如 {"current_app":"audio"}）：规则库 state 列据此门控。由 engine 按请求设置。
_STATE: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar("fewshot_state", default={})


def set_state(state: dict[str, str]) -> None:
    _STATE.set(dict(state or {}))


def _parse_rule_state(raw: str) -> dict[str, str]:
    """规则 state 列：「k=v」，多个条件用 & 连接，全部满足才触发；空 = 不看状态。"""
    out: dict[str, str] = {}
    for part in (raw or "").split("&"):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip():
                out[k.strip()] = v.strip()
    return out


def _state_ok(need: dict[str, str]) -> bool:
    cur = _STATE.get()
    return all(cur.get(k) == v for k, v in need.items())


def matched_rules(query: str) -> list[str]:
    """命中的规则 id（按优先级，最多 fewshot_rules_max 条）。触发：正则 match 命中，或实体词典命中 entity 类型；
    require 须同时命中；exclude 命中则不触发；state 列非空时终端状态须全部吻合。"""
    lib = _rule_lib()
    if lib is None:
        return []
    ent, _ = _entity()
    etypes = {t for _s, _e, n in ent.match(query) for t in ent.types[n]} if ent is not None else set()
    out = []
    for r in lib:
        hit = bool(r["match"] and r["match"].search(query)) or bool(r["entity"] & etypes)
        if not hit or (r["require"] and not r["require"].search(query)) or (r["exclude"] and r["exclude"].search(query)):
            continue
        if r["state"] and not _state_ok(r["state"]):
            continue
        out.append(r)
    return [r["id"] for r in out[: get_settings().fewshot_rules_max]]


def rules_block(query: str) -> str:
    lib = _rule_lib()
    if lib is None:
        return "\n".join(r["text"] for r in _RULES
                         if any(re.search(p, query) for p in r["match"])
                         and not any(re.search(p, query) for p in r["exclude"]))
    ids = set(matched_rules(query))
    return "\n".join(r["text"] for r in lib if r["id"] in ids)


# ---------------------------------------------------------------------------
# L3 BM25 相似示例
# ---------------------------------------------------------------------------
_K1, _B = 1.2, 0.75
_STOP = set("的了吗呢吧啊呀我你他她它们给帮请要想看听放播放一下个些点再把被和与或及就都也还在是有")


def _nq(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _tok(s: str) -> list[str]:
    import jieba
    s = re.sub(r"[\s，。！？、,.!?《》“”\"'；;：:（）()]", "", s or "")
    return [w for w in jieba.lcut(s) if w not in _STOP] + [s[i:i + 2] for i in range(len(s) - 1)]


class _Index:
    def __init__(self, path: Path) -> None:
        import jieba
        jieba.setLogLevel(60)
        self.docs: list[dict] = []
        paths = path if isinstance(path, (list, tuple)) else [path]
        rows = (r for p in paths for r in csv.DictReader(open(p, encoding="utf-8-sig")))
        holdout = _eval_holdout()
        self.held_out = 0
        for r in rows:
            if holdout and _nq(r.get("seed_query") or r.get("query") or "") in holdout:
                self.held_out += 1
                continue
            d = _DOMAIN.get((r.get("domain") or "").strip())
            tool = _TOOL_ALIAS.get((r.get("tool") or "").strip(), (r.get("tool") or "").strip())
            q = (r.get("query") or "").strip()
            if not (d and tool and q):
                continue
            tp = (r.get("tool_param") or "").strip()
            try:
                params = json.loads(tp) if tp else {}
            except json.JSONDecodeError:
                continue
            plan = [{"q": q, "d": d, "vt": f"{d}:{tool}", "params": params}]
            # seed：同一种子的改写家族共用，检索时每个家族只取一条（缺列时退化为 query 本身）
            self.docs.append({"q": q, "qn": _nq(q), "seed": _nq(r.get("seed_query") or q),
                              "pattern": (r.get("pattern") or "").strip(),
                              # state 列（同 rules.csv：「k=v」用 & 连接）：非空时仅在终端状态吻合时可被检索
                              "state": _parse_rule_state(r.get("state") or ""),
                              "text": f"用户：{q}\n{json.dumps(plan, ensure_ascii=False, separators=(',', ':'))}"})
        self.tf = [collections.Counter(_tok(d["q"])) for d in self.docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df: collections.Counter = collections.Counter()
        self.post: dict[str, list[int]] = collections.defaultdict(list)
        for i, t in enumerate(self.tf):
            for w in t:
                df[w] += 1
                self.post[w].append(i)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search(self, q: str, k: int, min_score: float, exclude_self: bool) -> list[int]:
        qn = _nq(q)
        sc: dict[int, float] = collections.defaultdict(float)
        for w in set(_tok(q)):
            idf = self.idf.get(w)
            if not idf:
                continue
            for i in self.post[w]:
                f = self.tf[i][w]
                sc[i] += idf * f * (_K1 + 1) / (f + _K1 * (1 - _B + _B * self.len[i] / self.avg))
        out = []
        seeds: set[str] = set()
        for i, s in sorted(sc.items(), key=lambda x: (-x[1], x[0])):
            if exclude_self and self.docs[i]["qn"] == qn:
                continue
            if s < min_score:
                break
            need = self.docs[i].get("state")
            if need and not _state_ok(need):      # 带 state 的示例（如有声 APP 内「下一集」）只在该状态下出现
                continue
            seed = self.docs[i].get("seed") or self.docs[i]["qn"]
            if seed in seeds:                     # 同一种子的改写只留分数最高的一条，避免 top-k 被同义句占满
                continue
            seeds.add(seed)
            out.append(i)
            if len(out) >= k:
                break
        return out


    def top_score(self, q: str, exclude_self: bool = True) -> float:
        """本轮 query 在库里的最高 BM25 分（排除与 query 完全相同的条目）；无命中为 0。"""
        qn = _nq(q)
        sc: dict[int, float] = collections.defaultdict(float)
        for w in set(_tok(q)):
            idf = self.idf.get(w)
            if not idf:
                continue
            for i in self.post[w]:
                f = self.tf[i][w]
                sc[i] += idf * f * (_K1 + 1) / (f + _K1 * (1 - _B + _B * self.len[i] / self.avg))
        return max((v for i, v in sc.items() if not (exclude_self and self.docs[i]["qn"] == qn)), default=0.0)


_IDX: _Index | None = None
_IDX_PATH = ""


def _eval_holdout() -> set[str]:
    """fewshot_keep_eval_seeds=false 时，返回要从库里剔除的 seed（评测集 query 列，归一后）；保留或读不到时为空集。"""
    s = get_settings()
    if s.fewshot_keep_eval_seeds or not s.fewshot_eval_holdout:
        return set()
    try:
        with open(s.fewshot_eval_holdout, encoding="utf-8-sig") as f:
            return {_nq(r.get("query") or "") for r in csv.DictReader(f)} - {""}
    except OSError as exc:
        logger.warning("few-shot 评测剔除文件读取失败（按保留处理）：%s", exc)
        return set()
_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# 实体链接：词典最长匹配 → 类型占位符检索 + 实体参考块（不调模型）
# ---------------------------------------------------------------------------
_ENT_LABEL = {"歌曲": "歌曲（音乐域点歌）", "歌手": "歌手（音乐域）", "影视": "影视作品（vod）",
              "少儿": "少儿内容（children）", "人名": "人名（演员/导演）", "设备": "设备功能（device）"}


class _EntityDict:
    def __init__(self, paths: Path | list[Path]) -> None:
        """paths：一个或多个 entity_dict.csv（各启用域各一份，合并成同一张词典）。"""
        self.types: dict[str, list[str]] = {}
        self.labels: dict[str, str] = {}          # 可选 label 列：该名字的完整说明（如设备对象的标准写法），优先于类型标签
        paths = paths if isinstance(paths, (list, tuple)) else [paths]
        for p in paths:
            for r in csv.DictReader(open(p, encoding="utf-8-sig")):
                n = (r.get("name") or "").strip()
                ts = [t for t in (r.get("types") or "").split("|") if t in _ENT_LABEL]
                if len(n) >= 2 and ts:
                    # 跨域合并不覆盖已有多类型（首个域写进去的类型保留，后续只补新类型）
                    merged = self.types.setdefault(n, [])
                    merged.extend(t for t in ts if t not in merged)
                    if (r.get("label") or "").strip():
                        self.labels.setdefault(n, r["label"].strip())
        self.by_first: dict[str, list[str]] = collections.defaultdict(list)
        for n in sorted(self.types, key=len, reverse=True):
            self.by_first[n[0]].append(n)

    def match(self, q: str) -> list[tuple[int, int, str]]:
        """从左到右最长匹配，返回 [(start, end, name)]，互不重叠。"""
        out, i = [], 0
        while i < len(q):
            hit = next((n for n in self.by_first.get(q[i], ()) if q.startswith(n, i)), None)
            if hit:
                out.append((i, i + len(hit), hit))
                i += len(hit)
            else:
                i += 1
        return out

    def mask(self, q: str) -> str:
        # 设备对象不换占位符：「<设备>设置」会把无线网设置、壁画设置这类不同工具的句子混到一起
        spans = [x for x in self.match(q) if self.types[x[2]][0] != "设备"]
        for s, e, n in reversed(spans):
            q = q[:s] + f"<{self.types[n][0]}>" + q[e:]
        return q


class _MaskedIndex(_Index):
    """与基础库共用 docs（渲染原句示例），只把检索文本换成占位符版。"""

    def __init__(self, base: _Index, ent: _EntityDict) -> None:  # noqa: D401
        self.docs = base.docs
        self.tf = [collections.Counter(_tok(ent.mask(d["q"]))) for d in self.docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df: collections.Counter = collections.Counter()
        self.post = collections.defaultdict(list)
        for i, t in enumerate(self.tf):
            for w in t:
                df[w] += 1
                self.post[w].append(i)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}


_ENT: _EntityDict | None = None
_MIDX_ENT: _MaskedIndex | None = None
_ENT_KEY = ""


def _entity() -> tuple[_EntityDict | None, _MaskedIndex | None]:
    """实体词典与占位符索引（各启用域的 entity_dict.csv 合并）；关闭或无库或失败返回 (None, None)。"""
    global _ENT, _MIDX_ENT, _ENT_KEY
    if not get_settings().fewshot_entity_dict_enabled:
        return None, None
    paths = domains.enabled_paths("entity_dict.csv")
    idx = _index()
    if not paths or idx is None:
        return None, None
    key = f"{','.join(str(p) for p in paths)}|{_IDX_PATH}"
    with _LOCK:
        if _ENT is None or _ENT_KEY != key:
            try:
                ent = _EntityDict(paths)
                _MIDX_ENT, _ENT, _ENT_KEY = _MaskedIndex(idx, ent), ent, key
                logger.info("实体词典载入：%s（%d 个名字）", key, len(ent.types))
            except (OSError, csv.Error) as exc:
                logger.warning("实体词典载入失败（降级为不做实体链接）：%s", exc)
                return None, None
    return _ENT, _MIDX_ENT


def entity_block(query: str) -> str:
    ent, _ = _entity()
    if ent is None or not get_settings().fewshot_entity_hint:
        return ""
    seen, lines = set(), []
    for _s, _e, n in ent.match(query):
        if n not in seen:
            seen.add(n)
            lines.append(f"- {n}：" + (ent.labels.get(n) or " / ".join(_ENT_LABEL[t] for t in ent.types[n])))
    if not lines:
        return ""
    return ("【实体参考】（系统按名称匹配媒资词典得到，仅用于判断名字是什么；用户明确说了类别词或平台时以用户为准）\n"
            + "\n".join(lines))


# ---------------------------------------------------------------------------
# 检索入口：BM25（原句 + 实体占位符两路交替合并）
# ---------------------------------------------------------------------------
def _search_merged(idx: _Index, q: str, k: int, min_score: float, exclude_self: bool) -> list[int]:
    """检索入口。稠密/混合/pattern 路由已移除，只剩 BM25 两路合并。"""
    return _search_merged_bm25(idx, q, k, min_score, exclude_self)


def _search_merged_bm25(idx: _Index, q: str, k: int, min_score: float, exclude_self: bool) -> list[int]:
    """原句检索 + 占位符检索（有实体命中时）交替合并、去重，取前 k。"""
    hits = idx.search(q, k, min_score, exclude_self)
    ent, midx = _entity()
    if ent is None or midx is None or idx is not _IDX:
        return hits
    mq = ent.mask(q)
    if mq == q:
        return hits
    mh = midx.search(mq, k, min_score, exclude_self)
    out, seen, seeds = [], set(), set()
    for pair in zip(mh + [None] * k, hits + [None] * k):
        for i in pair:
            if i is None or i in seen:
                continue
            seed = idx.docs[i].get("seed") or idx.docs[i]["qn"]
            if seed in seeds:
                continue
            seen.add(i)
            seeds.add(seed)
            out.append(i)
    return out[:k]



# ---------------------------------------------------------------------------
# 示例日期换算：标注库里的相对时间（明天/周六/上周…）已按标注时的基准日写成绝对日期，
# 原样渲染会让模型照抄旧日期。渲染时按示例 query 里的相对词，把旧日期换成「当前时间」下的日期。
# 绝对日期的示例（「9月14日」「12月8日」）不含相对词，保持原样。
# ---------------------------------------------------------------------------
_NOW: contextvars.ContextVar = contextvars.ContextVar("fewshot_now", default=None)
_LIB_BASES = (datetime.date(2026, 9, 11), datetime.date(2026, 8, 24))   # 标注库使用过的基准日
_WD = "一二三四五六日"
_REL_DAY = {"前天": -2, "昨天": -1, "昨日": -1, "今天": 0, "今日": 0, "今晚": 0, "明天": 1, "明日": 1, "后天": 2}
_RE_WEEKDAY = re.compile(r"((?<!一)下|上|本|这)?(?:周|星期|礼拜)([一二三四五六日天])")
_RE_WEEK = re.compile(r"((?<!一)下|上|本|这)(?:周|星期|礼拜)(?![一二三四五六日天末])")
_RE_DATE8 = re.compile(r"(?<!\d)(20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?!\d)")
# history 工具的观看时间 time 用 yyyy-MM-dd（如 "2026-08-23 00:00:00"），与 yyyyMMdd 同口径换算
_RE_DATE10 = re.compile(r"(?<!\d)(20\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))(?!\d)")


def _rel_dates(query: str, today: datetime.date) -> list[datetime.date] | None:
    """示例 query 里的相对时间在 today 下对应的日期（单日 [d]，整周 [周一, 周日]）；无相对词返回 None。"""
    for w, off in _REL_DAY.items():
        if w in query:
            return [today + datetime.timedelta(days=off)]
    mon = today - datetime.timedelta(days=today.weekday())
    m = _RE_WEEKDAY.search(query)
    if m:
        wk = {"上": -7, "下": 7}.get(m.group(1) or "", 0)
        i = _WD.index("日" if m.group(2) == "天" else m.group(2))
        return [mon + datetime.timedelta(days=wk + i)]
    m = _RE_WEEK.search(query)
    if m:
        a = mon + datetime.timedelta(days={"上": -7, "下": 7}.get(m.group(1), 0))
        return [a, a + datetime.timedelta(days=6)]
    return None


def _rebase_dates(text: str, now: datetime.date | None) -> str:
    """把示例（「用户：q\n计划 JSON」）里按标注基准日写的相对日期换成 now 下的日期。"""
    if now is None or "\n" not in text:
        return text
    head, _, plan = text.partition("\n")
    q = head[3:] if head.startswith("用户：") else head
    new = _rel_dates(q, now)
    if new is None:
        return text
    found = set(_RE_DATE8.findall(plan)) | set(_RE_DATE10.findall(plan))
    if not found:
        return text
    for base in _LIB_BASES:
        old = _rel_dates(q, base)
        if old is None or len(old) != len(new):
            continue
        mp = {}
        for fmt in ("%Y%m%d", "%Y-%m-%d"):
            mp.update({o.strftime(fmt): n.strftime(fmt) for o, n in zip(old, new)})
        if any(k in found for k in mp):
            sub = lambda m: mp.get(m.group(1), m.group(1))  # noqa: E731
            return head + "\n" + _RE_DATE10.sub(sub, _RE_DATE8.sub(sub, plan))
    return text


# ---------------------------------------------------------------------------
# 示例槽值占位（HC_FEWSHOT_MASK_SLOTS=1）：示例里的开放槽值（歌名/片名/人名/球队…）在 query 与计划里
# 同步换成 {歌名} 这类占位符，示例只教「句式 → 工具 + 参数结构」，取值只能来自本轮用户原话，
# 避免模型照抄相近示例的具体名字（如「QQ音乐来一首歌曲天际」抄成示例里的「折子戏」）。
# 闭集槽值（分类/标签/年级/语言/是否免费等）保留原值：它们本身就是要学的归一化写法。
# 只替换在示例 query 里原样出现的值（否则占位符在 query 侧无对应，反而丢信息）。
# ---------------------------------------------------------------------------
_SLOT_KEY = {"song": "歌名", "singer": "歌手", "album": "专辑", "lyricist": "作词", "composer": "作曲",
             "keywords": "歌名", "ip": "IP名", "lyrics": "歌词", "person_name": "人名", "sport_team": "球队"}
_SLOT_FIELD = {"title": "片名", "role": "角色", "actor": "演员", "director": "导演", "dubbing": "配音演员",
               "entertainer": "艺人", "hostess": "主持人", "writer": "编剧", "company": "出品方",
               "sport_team": "球队", "sport_team_home": "球队", "sport_team_guest": "球队", "sport_star": "球星",
               # 奖项：示例里的具体奖名会被照抄（「国剧盛典获奖电视剧」抄成示例的「金鹰奖」），按开放槽处理
               "prize": "奖项"}
_PH_RE = re.compile(r"\{(?:" + "|".join(sorted(set(_SLOT_KEY.values()) | set(_SLOT_FIELD.values()))) + r")\d*\}")
_MASK_NOTE = ("【示例占位符说明】上面示例里的 {歌名}{片名}{歌手}{球队}{奖项} 等是占位符，代表任意一个具体名字；"
              "输出时必须换成本轮用户原话里的名字，不要输出占位符本身，也不要沿用其他示例里的名字。")


def _slot_values(plan: Any) -> list[tuple[str, str]]:
    """计划 JSON 里的开放槽值 [(值, 类型)]。"""
    out: list[tuple[str, str]] = []

    def leaf(label: str, v: Any) -> None:
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, str) and len(x.strip()) >= 2:
                out.append((x.strip(), label))

    def walk(o: Any, key: str = "") -> None:
        if isinstance(o, dict):
            f = o.get("field")
            if isinstance(f, str) and f in _SLOT_FIELD:
                leaf(_SLOT_FIELD[f], o.get("value"))
                leaf(_SLOT_FIELD[f], o.get("values"))
            for k, v in o.items():
                if k in _SLOT_KEY and key == "params":
                    leaf(_SLOT_KEY[k], v)
                else:
                    walk(v, k)
        elif isinstance(o, list):
            for x in o:
                walk(x, key)

    walk(plan)
    return out


def _mask_slots(text: str) -> str:
    """「用户：q\\n计划 JSON」→ 开放槽值同步换成占位符；解析失败或无可替换值时原样返回。"""
    head, sep, plan_s = text.partition("\n")
    if not sep or not head.startswith("用户："):
        return text
    q = head[3:]
    try:
        plan = json.loads(plan_s)
    except json.JSONDecodeError:
        return text
    labels: dict[str, str] = {}
    for v, lb in _slot_values(plan):
        if v in q and v not in labels:
            labels[v] = lb
    if not labels:
        return text
    # 同类型多个不同值 → {歌名1}{歌名2}；单个 → {歌名}
    by_lb: dict[str, list[str]] = collections.defaultdict(list)
    for v, lb in labels.items():
        by_lb[lb].append(v)
    ph = {v: (f"{{{lb}}}" if len(vs) == 1 else f"{{{lb}{i + 1}}}")
          for lb, vs in by_lb.items() for i, v in enumerate(vs)}
    pat = re.compile("|".join(re.escape(v) for v in sorted(ph, key=len, reverse=True)))
    return pat.sub(lambda m: ph[m.group(0)], text)


def _dedup(texts) -> list[str]:
    """去掉渲染后完全相同的示例（占位后不同名字的同句式示例会重合）。"""
    return list(dict.fromkeys(texts))


def _render(text: str) -> str:
    text = _rebase_dates(text, _NOW.get())
    return _mask_slots(text) if get_settings().fewshot_mask_slots else text


def _lib_paths() -> list[Path]:
    """各启用域的 domains/<域>/fewshot.csv，合并成同一个检索索引（按 enabled_domains 顺序）。"""
    return domains.enabled_paths("fewshot.csv")


def _lib_path() -> Path | None:
    """首个启用的 few-shot 库（无启用域时 None）。"""
    paths = _lib_paths()
    return paths[0] if paths else None


def _index() -> _Index | None:
    global _IDX, _IDX_PATH
    paths = _lib_paths()
    if not paths:
        return None
    s = get_settings()
    key = ",".join(str(p) for p in paths) + f"|keep_eval={s.fewshot_keep_eval_seeds}|{s.fewshot_eval_holdout}"
    with _LOCK:
        if _IDX is None or _IDX_PATH != key:
            try:
                _IDX = _Index(paths)
                _IDX_PATH = key
                logger.info("few-shot 库载入：%s（%d 条，剔除评测 seed 家族 %d 条）", key, len(_IDX.docs), _IDX.held_out)
            except (OSError, csv.Error) as exc:
                logger.warning("few-shot 库载入失败（降级为无示例）：%s", exc)
                return None
    return _IDX


_EX_HEAD = "【相似请求的标注示例（按关键词检索，供参考工具选择与参数写法；以本轮请求为准，不要照抄取值）】\n"


def examples_block(query: str) -> str:
    s = get_settings()
    idx = _index()
    if idx is None or not idx.docs:
        return ""
    hits = _search_merged(idx, query, s.fewshot_topk, s.fewshot_min_score, s.fewshot_exclude_self)
    if not hits:
        return ""
    return _EX_HEAD + "\n\n".join(_dedup(_render(idx.docs[i]["text"]) for i in hits))


# ---------------------------------------------------------------------------
# 多意图（串/并行）：实验见 experiments/retrieval/multi_context.py（arm multi_clause）
# ---------------------------------------------------------------------------
# 连接词切分（只在明确的串/并连接词处切；「2020年之后」「一起看」「还有吗」「再见」等不切）
_CONNECT = re.compile(r"(?:并且|同时|一起(?!看|观看|主持|唱|在|玩|学)|顺便|顺带|之后就|(?<![\d年月日号点分秒天周])之后|然后|随后|"
                      r"(?<!意甲|英超|中超|西甲|德甲|法甲)接下来(?!的)|接着|再帮我|再把|再给我|(?<![不一音量声音])再(?!见|次|来一|看一|听一|放一|推荐|选|大|小|高|低))")
# 无连接词时的纯标点切分：仅当至少两段都含动作/设备词
_ACT = re.compile(r"播放|放|打开|关闭|关掉|关|调|设置|切换|换|看|听|搜索|找|推荐|开|启动|进入|来|声音|音量|亮度|"
                  r"全屏|小屏|静音|暂停|快进|快退|定时|屏保|壁纸|模式")
_MRULE = """【多意图拆单提示】本句含多个独立动作：每个动作各输出一条普通条目（各自 d/vt/params），
条目顺序即执行顺序，与用户说出的顺序一致（用户用「先X」「X之前」「X完再」明确指定次序时按指定次序，如"听杨家将，先调大音量"→ 调音量在前）；「然后/接着/随后/之后/再」等只表示先后执行，不是指代依赖，不要写成依赖条目。
设备操作（音量、亮度、全屏、关机、换一个/下一首、定时等）单独成条，不要并进内容检索条目。"""

# HC_MULTI_GUIDE=1：多意图通用口径（与具体说法无关；只在多意图示例块注入时追加）
_MGUIDE = """【多意图通用口径（与上文示例或提示冲突时，以本段为准）】
- 内容步落域：儿歌/童谣/儿童歌曲（含卡通角色的歌，如"XX音乐""XX的歌"）、评书、相声、故事 → audio:audio_search {"action":"play"}，
  不要走 children:educ_search_all，也不要走 vod/fan；有具体歌名或歌手的普通歌曲 → music:music_song_search；
  只说"音乐/歌/歌曲/轻音乐"无具体名 → music:music_song_recommend {}。"听/播放/唱一首 + 歌名"是点歌（music_song_search），
  只有明确说 K歌/伴奏/我要唱 才用 music_ksong_search。曲风/榜单词（流行、热歌、抖音热歌）填进 music_song_search 的 tag/toplist。
- 歌名/歌手抽取：去掉"歌曲/音乐/的歌"等类别后缀，只填原话里出现的名字，不要补充用户没说的歌手。
- 打开某音乐应用（酷狗/QQ音乐）+ 具体歌名 → 只按歌名走 music_song_search；"打开QQ音乐"后接"随机播放/循环播放"仍要拆出 playback_control。
- 历史：说"历史记录/播放记录"且与音乐、听歌语境相关或未指明类别时 → music:music_song_history。
- 设备参数：音量"调到/设置到 N"→operation=设置；"加到/升到/大到 N"→提高；"降到/关到/小到 N"→降低；只说"调一下音量"→提高。
  定时熄屏/定时关机 → device:timer_control（不是 screensaver_control）；重启 → power_control {"operation":"关闭","object":"重启"}。
- 步骤：用户改口（换成/改成）只保留最后一个内容；"返回主页/回到首页"这类导航与点播同时出现时不单独成步；
  "打开音乐历史"后又点播具体歌曲时，只保留点播步；条目顺序与用户说出的顺序一致，用户用「先X」明确指定次序时，X 排最前。
- 输出前自检：①每个内容步是否按上面的落域口径选了工具（儿歌类=audio_search，不是 educ_search_all）；
  ②"定时"类是否用 timer_control；③音量动词与 operation 是否对应。上文示例与本段冲突时按本段。"""


def split_clauses(q: str) -> list[str]:
    """按连接词切子句；无连接词时仅在「≥2 段都含动作/设备词」时按标点切。返回长度 ≥2 的子句列表。"""
    strip = " ，,。！!～~；;"
    parts = [p.strip(strip) for p in _CONNECT.split(q or "")]
    parts = [re.sub(r"^(帮我|请|给我|麻烦)", "", p) for p in parts if len(p) >= 2]
    if len(parts) >= 2:
        return parts
    ps = [p.strip() for p in re.split(r"[，,；;。！!～~]+", q or "") if len(p.strip()) >= 2]
    if len(ps) >= 2 and sum(bool(_ACT.search(p)) for p in ps) >= 2:
        return ps
    return [q] if q else []


class _MultiIndex(_Index):
    """多意图库：CSV 列 query, plan, domains（多步计划 JSON + 该示例涉及的域）。

    domains 形如 "device|music"。加载时只收「示例涉及的域全在当前 HC_DOMAINS 内」的行 ——
    域集合没配到 device 时，device 类示例对模型无意义，反而干扰。
    """

    def __init__(self, path: Path, enabled: tuple[str, ...] | None = None) -> None:  # noqa: D401
        import jieba
        jieba.setLogLevel(60)
        self.docs = []
        allow = set(enabled or domains.enabled_domains())
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            q, plan = (r.get("query") or "").strip(), (r.get("plan") or "").strip()
            if not (q and plan):
                continue
            need = {d for d in (r.get("domains") or "").split("|") if d}
            if need and not need <= allow:      # 覆盖不全 → 跳过
                continue
            self.docs.append({"q": q, "qn": _nq(q), "text": f"用户：{q}\n{plan}"})
        self.tf = [collections.Counter(_tok(d["q"])) for d in self.docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df: collections.Counter = collections.Counter()
        self.post = collections.defaultdict(list)
        for i, t in enumerate(self.tf):
            for w in t:
                df[w] += 1
                self.post[w].append(i)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}


_MIDX: _MultiIndex | None = None
_MIDX_PATH = ""


def _multi_index() -> _MultiIndex | None:
    global _MIDX, _MIDX_PATH
    lib = (get_settings().fewshot_multi_lib or "").strip()
    if not lib:
        return None
    path = Path(lib) if Path(lib).is_absolute() else _BASE / lib
    # 缓存键带上启用域集合：改 HC_DOMAINS 后示例过滤结果会变，不能复用旧索引
    key = f"{path}|{','.join(domains.enabled_domains())}"
    with _LOCK:
        if _MIDX is None or _MIDX_PATH != key:
            try:
                _MIDX = _MultiIndex(path)
                _MIDX_PATH = key
                logger.info("多意图 few-shot 库载入：%s（%d 条，域覆盖过滤后）", path, len(_MIDX.docs))
            except (OSError, csv.Error) as exc:
                logger.warning("多意图 few-shot 库载入失败（降级为单意图口径）：%s", exc)
                return None
    return _MIDX


def multi_context_block(query: str) -> str:
    """≥2 子句且配置了多意图库时：拆单提示 + 多意图示例 + 各子句单意图示例/规则；否则空串。"""
    clauses = split_clauses(query)
    midx = _multi_index()
    if midx is None:
        return ""
    s = get_settings()
    if len(clauses) < 2:
        # 规则没切出子句时，按检索分数判断：多意图库最高分 / 单意图库最高分 ≥ 阈值 → 仍注入多意图示例
        if s.fewshot_multi_trigger != "score":
            return ""
        idx = _index()
        sm, ss = midx.top_score(query), (idx.top_score(query) if idx is not None else 0.0)
        if sm <= 0 or sm < s.fewshot_multi_ratio * max(ss, 1e-6):
            return ""
        clauses = [query]
    parts = [_MRULE]
    eb = entity_block(query)
    if eb:
        parts.append(eb)
    for c in [query] + clauses:                        # 整句 + 子句级规则提示（去重）
        r = rules_block(c)
        if r and r not in parts:
            parts.append(r)
    hits = midx.search(query, s.fewshot_multi_topk, s.fewshot_min_score, s.fewshot_exclude_self)
    if hits:
        parts.append("【相似多意图请求的标注示例（按关键词检索；参考拆分方式、顺序、工具与参数写法，以本轮请求为准）】\n"
                     + "\n\n".join(_dedup(_render(midx.docs[i]["text"]) for i in hits)))
    idx = _index()
    if idx is not None:
        seen, ex = set(), []
        for c in clauses:
            for i in _search_merged(idx, c, s.fewshot_clause_topk, 3.0, True):
                if i not in seen:
                    seen.add(i)
                    ex.append(_render(idx.docs[i]["text"]))
        ex = _dedup(ex)
        if ex:
            parts.append("【各子句相似请求的单意图标注示例（供参考每个子句的工具与参数写法）】\n" + "\n\n".join(ex))
    if s.multi_guide:                                   # 放最末：与上文示例/提示冲突时以此为准
        parts.append(_MGUIDE)
    return "\n" + "\n".join(parts)


def warmup() -> None:
    """开启时在启动期预建索引（BM25 + 多意图 + 实体词典 + 规则库），避免首个请求等待。"""
    if get_settings().fewshot_enabled:
        _index()
        _multi_index()
        _entity()
        _rule_lib()


def context_block(query: str) -> str:
    """规则 + 示例；关闭或失败返回空串。"""
    if not get_settings().fewshot_enabled:
        return ""
    try:
        multi = multi_context_block(query)
        if multi:
            return multi
        parts = [b for b in (rules_block(query), entity_block(query), examples_block(query)) if b]
        if parts and get_settings().multi_guide and len(_ACT.findall(query)) >= 2:   # 未切出子句但含多个动作词
            parts.append(_MGUIDE)
    except Exception as exc:  # noqa: BLE001
        logger.warning("few-shot context 生成失败（降级）：%s", exc)
        return ""
    return ("\n" + "\n".join(parts)) if parts else ""


def _with_mask_note(block: str) -> str:
    """示例里出现了占位符 → 末尾追加占位符说明。"""
    return block + "\n" + _MASK_NOTE if block and _PH_RE.search(block) else block


def system_prompt(base_prompt: str, query: str, now: datetime.datetime | None = None) -> str:
    """首轮 system：开启时修正静态冲突 + 末尾追加动态 context；关闭时原样返回。
    now：当前时间（北京时间），用于把示例里的相对日期换算到当前日期；缺省不换算。"""
    if not get_settings().fewshot_enabled:
        return base_prompt
    tok = _NOW.set(now.date() if now else None)
    try:
        return fix_static(base_prompt) + _with_mask_note(context_block(query))
    finally:
        _NOW.reset(tok)
