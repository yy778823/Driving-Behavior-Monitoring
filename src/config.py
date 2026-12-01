"""项目配置加载与路径解析。

所有模块共享同一份 YAML 配置，避免在代码中散落魔法数字。
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


DEFAULT_CONFIG: dict[str, Any] = {
    "project": {
        "name": "基于模拟车辆遥测数据的无线传感网络驾驶行为监测与分级告警系统",
        "short_name": "驾驶行为监测与分级告警系统",
        "version": "1.0.0",
        "seed": 42,
    },
    "data": {
        "csv_path": "data/Driver_Behavior.csv",
        "target": "behavior_label",
        "labels": ["Safe", "Aggressive", "Distracted"],
        "features": [],
        "feature_groups": {},
    },
    "split": {"test_size": 0.15, "val_size": 0.15, "stratify": True},
    "model": {
        "n_estimators": 600,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 20,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "min_split_gain": 0.0,
        "early_stopping_rounds": 60,
        "n_jobs": -1,
        "verbosity": -1,
    },
    "wsn": {
        "loss_rates": [0.0, 0.05, 0.10, 0.20],
        "delay_min_ms": 10,
        "delay_max_ms": 50,
        "seeds": [42, 43, 44],
        "default_loss_rate": 0.10,
        "default_seed": 42,
    },
    "alerts": {
        "fallback_thresholds": {"level1": 0.40, "level2": 0.60, "level3": 0.80},
        "target_precision": {"level1": 0.85, "level2": 0.95, "level3": 0.99},
        "rules": [],
    },
    "paths": {
        "artifacts": "artifacts",
        "model_dir": "artifacts/models",
        "metrics_dir": "artifacts/metrics",
        "figures_dir": "artifacts/figures",
        "logs_dir": "artifacts/logs",
        "experiments_dir": "artifacts/experiments",
        "reports_dir": "artifacts/reports",
        "alerts_dir": "artifacts/alerts",
    },
}


class ConfigError(RuntimeError):
    """配置缺失或非法。"""


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取 YAML 配置；未提供的键由默认值补齐。

    ``path`` 为 None 时读取 ``config/config.yaml``（存在的话）。
    """

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"配置文件格式错误（顶层必须是映射）：{config_path}")
        cfg = _deep_merge(cfg, loaded)
    elif path is not None:
        raise ConfigError(f"配置文件不存在：{config_path}")

    cfg["_meta"] = {
        "root": str(PROJECT_ROOT),
        "config_path": str(config_path),
        "loaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    features = cfg.get("data", {}).get("features") or []
    if not features:
        raise ConfigError("data.features 不能为空，请检查 config/config.yaml")
    if len(features) != len(set(features)):
        raise ConfigError("data.features 存在重复字段")
    return cfg


def root_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg.get("_meta", {}).get("root", PROJECT_ROOT))


def resolve_path(cfg: dict[str, Any], dotted_key: str) -> Path:
    """把配置中的相对路径解析为项目绝对路径。"""

    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"配置项不存在：{dotted_key}")
        node = node[part]
    path = Path(str(node))
    return path if path.is_absolute() else root_path(cfg) / path


def get_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    """返回并创建所有产物目录。"""

    paths = {name: resolve_path(cfg, f"paths.{name}") for name in cfg["paths"]}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def snapshot_config(
    cfg: dict[str, Any], destination: str | Path | None = None
) -> dict[str, Any] | Path:
    """保存一份可复现的实验配置快照（剔除内部字段）。

    ``destination`` 为 None 时只返回可 JSON 序列化的字典，便于嵌入实验 JSON。
    """

    clean = {key: value for key, value in cfg.items() if not key.startswith("_")}
    payload = {
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": clean,
    }
    if destination is None:
        return payload
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return destination


def feature_groups(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """返回特征分组；校验每个特征恰好属于一个节点。"""

    groups = cfg["data"].get("feature_groups") or {}
    if not groups:
        raise ConfigError("data.feature_groups 不能为空")
    seen: dict[str, str] = {}
    normalized: dict[str, dict[str, Any]] = {}
    for key, group in groups.items():
        feats = list(group.get("features") or [])
        if not feats:
            raise ConfigError(f"特征组 {key} 没有字段")
        for feature in feats:
            if feature in seen:
                raise ConfigError(f"特征 {feature} 同时出现在 {seen[feature]} 和 {key}")
            seen[feature] = key
        normalized[key] = {
            "name": group.get("name", key),
            "node_id": group.get("node_id", key),
            "features": feats,
        }
    missing = [f for f in cfg["data"]["features"] if f not in seen]
    if missing:
        raise ConfigError(f"以下特征未分配到任何传感节点：{missing}")
    return normalized


def label_order(cfg: dict[str, Any]) -> list[str]:
    return list(cfg["data"]["labels"])


def all_features(cfg: dict[str, Any]) -> list[str]:
    return list(cfg["data"]["features"])


def ensure_columns(cfg: dict[str, Any], columns: Iterable[str]) -> list[str]:
    required = all_features(cfg) + [cfg["data"]["target"]]
    columns = set(columns)
    return [column for column in required if column not in columns]
