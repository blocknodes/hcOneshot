"""audio_history.time：模型填相对时间短语（「昨天晚上」「最近一周」「这几天」），这里换算成下游要的
"yyyy-MM-dd HH:mm:ss TO yyyy-MM-dd HH:mm:ss"（北京时间，起止均含）。

换算口径取自有声工具 schema（有声工具 0721 / 1130 tab 的 audio_history description）：
  月：本月 / 上个月 / 上上个月 → 当月 1 日 00:00:00 至月末 23:59:59
  周：周一开始；本周/这周/上周/上上周，以及「上周三」这类单日
  日：今天 / 昨天 / 前天 / 大前天；本月第一天/最后一天、上个月第一天/最后一天
  时段：凌晨 01-04:59:59、早上 05-07:59:59、上午 08-10:59:59、中午 11-12:59:59、下午 13-16:59:59、
        傍晚 17-18:59:59、晚上 19-22:59:59、深夜 23:00:00-次日 00:59:59；只说时段按当天
  不支持：跨多天 + 日内时段（「上周晚上」「本月早上」）→ 不换算，原样交给下游返回 INVALID_PARAMETER。
schema 没定义、按常识补的（评测集里出现过）：
  最近/近/过去 N 天|周|个月|年、这几天/这几日（=最近 3 天）、一周内（=最近 7 天）、今年/去年、本月第一周
  「最近 N 天」= 含今天往前共 N 天，至今天 23:59:59。

已经是合法时间范围的值原样返回；认不出的短语也原样返回（不臆造日期）。
"""
from __future__ import annotations

import calendar
import datetime
import re

RANGE_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} TO \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")

_SEG = {  # 时段 → (起, 止, 止是否跨到次日)
    "凌晨": ("01:00:00", "04:59:59", False),
    "早": ("05:00:00", "07:59:59", False), "早上": ("05:00:00", "07:59:59", False),
    "清晨": ("05:00:00", "07:59:59", False),
    "上午": ("08:00:00", "10:59:59", False),
    "中": ("11:00:00", "12:59:59", False), "中午": ("11:00:00", "12:59:59", False),
    "正午": ("11:00:00", "12:59:59", False),
    "下午": ("13:00:00", "16:59:59", False),
    "傍晚": ("17:00:00", "18:59:59", False), "黄昏": ("17:00:00", "18:59:59", False),
    "晚上": ("19:00:00", "22:59:59", False), "晚": ("19:00:00", "22:59:59", False),
    "深夜": ("23:00:00", "00:59:59", True), "子夜": ("23:00:00", "00:59:59", True),
}
_DAY_OFF = {"今天": 0, "今日": 0, "昨天": -1, "昨日": -1, "前天": -2, "大前天": -3}
_DAY_SEG_SHORT = {"今晚": ("今天", "晚上"), "昨晚": ("昨天", "晚上"), "前晚": ("前天", "晚上"),
                  "今早": ("今天", "早上"), "昨早": ("昨天", "早上")}
_WD = "一二三四五六日天"
_CN = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "半": 0.5}
_MULTI_DAY = re.compile(r"周|星期|礼拜|月|年|几天|几日|一周内|最近|近|过去")


def _num(s: str) -> float | None:
    if s.isdigit():
        return float(s)
    if s in _CN:
        return float(_CN[s])
    if len(s) == 2 and s[0] == "十" and s[1] in _CN:          # 十五
        return 10 + _CN[s[1]]
    if len(s) == 2 and s[1] == "十" and s[0] in _CN:          # 二十
        return _CN[s[0]] * 10
    return None


def _fmt(a: datetime.date, b: datetime.date, t0: str = "00:00:00", t1: str = "23:59:59") -> str:
    return f"{a:%Y-%m-%d} {t0} TO {b:%Y-%m-%d} {t1}"


def _month(today: datetime.date, off: int) -> tuple[datetime.date, datetime.date]:
    y, m = today.year, today.month + off
    while m < 1:
        y, m = y - 1, m + 12
    while m > 12:
        y, m = y + 1, m - 12
    return datetime.date(y, m, 1), datetime.date(y, m, calendar.monthrange(y, m)[1])


def _days_back(today: datetime.date, n: int) -> tuple[datetime.date, datetime.date]:
    return today - datetime.timedelta(days=max(1, n) - 1), today


def _date_of(phrase: str, today: datetime.date) -> tuple[datetime.date, datetime.date] | None:
    """日期部分 → (起日, 止日)；认不出返回 None。"""
    p = phrase
    if p in _DAY_OFF:
        d = today + datetime.timedelta(days=_DAY_OFF[p])
        return d, d
    mon = today - datetime.timedelta(days=today.weekday())
    m = re.fullmatch(r"(上上|上|本|这)(?:个)?(?:周|星期|礼拜)([一二三四五六日天])?", p)
    if m:
        wk = {"上上": -14, "上": -7, "本": 0, "这": 0}[m.group(1)]
        start = mon + datetime.timedelta(days=wk)
        if m.group(2):
            d = start + datetime.timedelta(days=_WD.index(m.group(2)) if m.group(2) != "天" else 6)
            return d, d
        return start, start + datetime.timedelta(days=6)
    m = re.fullmatch(r"(?:周|星期|礼拜)([一二三四五六日天])", p)            # 只说「周三」→ 本周
    if m:
        d = mon + datetime.timedelta(days=_WD.index(m.group(1)) if m.group(1) != "天" else 6)
        return d, d
    m = re.fullmatch(r"(上上|上|本|这)(?:个)?月", p)
    if m:
        return _month(today, {"上上": -2, "上": -1, "本": 0, "这": 0}[m.group(1)])
    if p in ("本月第一天", "这个月第一天"):
        a, _ = _month(today, 0)
        return a, a
    if p in ("本月最后一天", "这个月最后一天"):
        _, b = _month(today, 0)
        return b, b
    if p == "上个月第一天":
        a, _ = _month(today, -1)
        return a, a
    if p == "上个月最后一天":
        _, b = _month(today, -1)
        return b, b
    if p in ("本月第一周", "这个月第一周"):
        a, _ = _month(today, 0)
        return a, a + datetime.timedelta(days=6 - a.weekday())             # 1 日至所在周的周日
    if p in ("今年", "本年"):
        return datetime.date(today.year, 1, 1), datetime.date(today.year, 12, 31)
    if p == "去年":
        return datetime.date(today.year - 1, 1, 1), datetime.date(today.year - 1, 12, 31)
    if p in ("这几天", "这几日", "最近几天", "近几天", "这两天"):
        return _days_back(today, 2 if p == "这两天" else 3)
    if p in ("一周内", "这一周内", "一周以内", "近一周", "最近一周", "过去一周"):
        return _days_back(today, 7)
    m = re.fullmatch(r"(?:最近|近|过去)([\d一两二三四五六七八九十半]+)(?:个)?(天|日|周|星期|月|年)(?:内|以内)?", p)
    if m:
        n = _num(m.group(1))
        if n is None:
            return None
        unit = m.group(2)
        if unit in ("天", "日"):
            return _days_back(today, int(n))
        if unit in ("周", "星期"):
            return _days_back(today, int(n * 7))
        if unit == "月":
            if n == 0.5:
                return _days_back(today, 15)
            a, _ = _month(today, -int(n))
            day = min(today.day, calendar.monthrange(a.year, a.month)[1])
            return datetime.date(a.year, a.month, day) + datetime.timedelta(days=1), today
        if unit == "年":
            if n == 0.5:
                a, _ = _month(today, -6)
                day = min(today.day, calendar.monthrange(a.year, a.month)[1])
                return datetime.date(a.year, a.month, day) + datetime.timedelta(days=1), today
            return datetime.date(today.year - int(n), today.month, min(today.day, 28)) + datetime.timedelta(days=1), today
    return None


def resolve(phrase: str, now: datetime.datetime) -> str:
    """相对时间短语 → 时间范围串。已是范围 / 认不出 / schema 明确不支持的组合 → 原样返回。"""
    if not isinstance(phrase, str):
        return phrase
    p = re.sub(r"\s+|的$", "", phrase.strip())
    if not p or RANGE_RE.match(p):
        return phrase
    today = now.date()
    for short, (day, seg) in _DAY_SEG_SHORT.items():
        if p == short:
            p = day + seg
    seg = next((s for s in sorted(_SEG, key=len, reverse=True) if p.endswith(s) and len(s) < len(p) + 1), None)
    day_part = p[: -len(seg)] if seg else p
    if seg and day_part and _MULTI_DAY.search(day_part):
        return phrase                                    # 「上周晚上」：跨多天 + 日内时段，schema 不支持
    if seg and not day_part:
        rng = (today, today)                             # 只说时段 → 当天
    else:
        rng = _date_of(day_part, today)
        if rng is None:
            return phrase
    a, b = rng
    if seg:
        if a != b:
            return phrase
        t0, t1, nxt = _SEG[seg]
        return _fmt(a, a + datetime.timedelta(days=1) if nxt else a, t0, t1)
    return _fmt(a, b)
