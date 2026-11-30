# ============================================================================
# 中文注释： 配置工厂：load_config/make_physics/make_demand/make_ocp_config 等（自 suite 拆分）。
# ============================================================================

"""试验配置装配模块（experiments.config）。

本模块是研究/试验脚本的配置工厂层：把 `configs/*.json` 的原始字典按各配置
dataclass 的字段白名单映射为类型化配置对象（物理模型、需求模板、OCP 规划
配置），并提供运行 provenance 记录。

职责边界：
- 只做“配置 -> 对象”的纯装配，不执行任何算法或试验；
- 物理数据一律来自 `data/model/aero_cfg2.json`（由 aircraft.parameters.load_model_bundle
  解析），配置文件仅提供采样/数值/运行协议；
- 本模块承接原 experiments.suite.py 中的工厂函数：suite 已收敛为纯 M0-M8
  方法学运行器，所有研究/试验脚本统一从这里导入配置工厂。

主要函数：load_config / make_physics / make_demand / make_ocp_config / provenance。
"""

from __future__ import annotations

import json
import os
from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping

from dr_tailsitter.aircraft.physics import PhysicsAdapter, PhysicsConfig
from dr_tailsitter.ocp.config import OCPConfig
from dr_tailsitter.capability.demand import demand_from_config
from dr_tailsitter.utils.utils import dependency_manifest, git_revision, sha256_file, sha256_json


def load_config(path: str | Path) -> dict[str, Any]:
    """读取 JSON 配置文件并返回字典。"""
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def make_physics(package_root: Path, config: Mapping[str, Any]) -> PhysicsAdapter:
    """按配置构造物理适配器（cfg2 数据由外层 core 解析）。"""
    source = dict(config.get("physics", {}))
    allowed = {field.name for field in fields(PhysicsConfig)}
    settings = {key: value for key, value in source.items() if key in allowed}
    return PhysicsAdapter.from_project_root(None, config=PhysicsConfig(**settings))


def make_demand(config: Mapping[str, Any]):
    """按配置构造需求模板（球/盒/椭圆等）。"""
    return demand_from_config(dict(config.get("demand", {})))


def make_ocp_config(
    config: Mapping[str, Any],
    *,
    direction: str | None = None,
    mode: str | None = None,
) -> OCPConfig:
    """按配置构造 OCP 规划配置；direction/mode 可命令行覆盖。"""
    planning = dict(config.get("planning", {}))
    allowed = {field.name for field in fields(OCPConfig)}
    settings = {key: value for key, value in planning.items() if key in allowed}
    settings["W"] = tuple(
        tuple(float(value) for value in row)
        for row in config.get("W", settings.get("W", ((1.0, 0.0), (0.0, 1.0))))
    )
    if direction is not None:
        settings["direction"] = str(direction)
    if mode is not None:
        settings["mode"] = str(mode)
    return OCPConfig(**settings)


def provenance(package_root: Path, config_path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    """生成一次运行的溯源记录（配置/代码哈希 + 依赖 + 证据边界声明）。"""
    mpl_cache = package_root / "results" / "mplconfig"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    return {
        "schema_version": "dr-tailsitter-run-provenance-v1",
        "package_root": str(package_root),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "config_sha256_json": sha256_json(config),
        "git_revision": git_revision(package_root),
        "dependencies": dependency_manifest(),
        "semantic_boundary": "paper-one independent OCP/capability/reserve/closed-loop evidence; paper-two planner and replay are not used as formal evidence",
    }