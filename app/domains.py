"""域注册表：本项目按「域」组织，每个域一份独立的数据目录。

目录结构（domains/<域>/，域名为 app 域：vod / children / education / music / audio / sports / device）：

    domains/vod/
      catalog.json      该域工具的 schema（由 domains/<域>/catalog.json 单独维护）
      fewshot.csv       few-shot 示例（列 domain,query,tool,tool_param,seed_query,pattern）
      entity.csv        实体库（列 name,domain,field,count,hint,seeds）
      entity_dict.csv   few-shot 侧实体词典（列 name,types,freq,source,label）
      rules.csv         规则库（列 id,domain,priority,match,require,exclude,entity,text）

    跨域共享数据放 domains/shared/（当前只有 multi.csv 多意图库），加载时按「域集合是否覆盖
    示例里出现的所有域」过滤：只有 query 涉及的域全在 HC_DOMAINS 里才收进来。

运行时只加载 HC_DOMAINS 里列出的域，任一文件缺失都降级为该块为空，不影响服务启动。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .config import _BASE, get_settings

logger = logging.getLogger("hcOneshot.domains")

# 全部可选域（与 catalog / models.DOMAINS 一致）
ALL_DOMAINS: tuple[str, ...] = ("vod", "children", "education", "music", "audio", "sports", "device")

# 域数据目录名：直接沿用 app 域名（不做别名映射，避免两套命名）
_DOMAIN_DIR = {d: d for d in ALL_DOMAINS}

# 每个域目录下应有的文件
FILES = ("catalog.json", "fewshot.csv", "entity.csv", "entity_dict.csv", "rules.csv")

SHARED = "shared"


def enabled_domains() -> tuple[str, ...]:
    """HC_DOMAINS 指定的域（保持用户书写顺序、去重、只取合法域名）。

    未配置时返回全部域（向后兼容：老部署不设该项即加载全部）。
    非法域名记 warning 后忽略；全部非法则退化为全部域，避免服务起来却什么都不加载。
    """
    raw = (get_settings().domains or "").strip()
    if not raw:
        return ALL_DOMAINS
    out, bad = [], []
    for s in raw.replace("，", ",").split(","):
        d = s.strip().lower()
        if not d:
            continue
        if d not in ALL_DOMAINS:
            bad.append(d)
            continue
        if d not in out:
            out.append(d)
    if bad:
        logger.warning("HC_DOMAINS 里的非法域名已忽略：%s（合法值：%s）",
                       ",".join(bad), ", ".join(ALL_DOMAINS))
    if not out:
        logger.warning("HC_DOMAINS 未解析出任何合法域，退化为加载全部域")
        return ALL_DOMAINS
    return tuple(out)


def is_enabled(domain: str) -> bool:
    """该域是否在本次启用集合内。"""
    return domain in enabled_domains()


def _root() -> Path:
    """域数据根目录（HC_DOMAINS_DIR，相对路径按项目根解析）。"""
    raw = (get_settings().domains_dir or "").strip()
    if not raw:
        return _BASE / "domains"
    p = Path(raw)
    return p if p.is_absolute() else _BASE / p


def domain_dir(domain: str) -> Path | None:
    """域数据目录；未知域返回 None。"""
    name = _DOMAIN_DIR.get(domain)
    if not name:
        return None
    return _root() / name


def data_path(domain: str, filename: str) -> Path | None:
    """域内某个数据文件的路径（不检查存在性）；未知域返回 None。"""
    d = domain_dir(domain)
    return (d / filename) if d else None


def shared_path(filename: str) -> Path:
    return _root() / SHARED / filename


def enabled_paths(filename: str) -> list[Path]:
    """启用域里存在的该文件路径（按 enabled_domains 顺序，跳过缺失的）。"""
    out = []
    for d in enabled_domains():
        p = data_path(d, filename)
        if p is not None and p.exists():
            out.append(p)
    return out


def missing_files() -> dict[str, list[str]]:
    """启用域里缺失的数据文件（启动自检 / 日志用）。"""
    out: dict[str, list[str]] = {}
    for d in enabled_domains():
        miss = [f for f in FILES if not (data_path(d, f) or Path()).exists()]
        if miss:
            out[d] = miss
    return out


def summary() -> dict[str, Any]:
    """当前域配置概览（/health、启动日志用）。"""
    doms = enabled_domains()
    return {"domains": list(doms), "missing": missing_files(),
            "data_dirs": {d: str(domain_dir(d)) for d in doms}}