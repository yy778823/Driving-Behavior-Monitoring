"""Pytest 共享夹具：配置与小规模合成数据（仅用于测试代码路径，不替代真实实验）。"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_paths, load_config  # noqa: E402
from src.data import validate_dataset  # noqa: E402


@pytest.fixture()
def cfg():
    return load_config()


@pytest.fixture()
def run_dir():
    """测试临时目录：直接建在工作区内。

    受限沙箱中用 mode=0o700 创建的目录会得到不可访问的 ACL，
    因此统一使用 os.makedirs 默认权限（0o777）并自行清理命名空间。
    """

    directory = ROOT / "artifacts" / "test_runs" / uuid.uuid4().hex[:12]
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@pytest.fixture()
def paths(run_dir, cfg):
    local = dict(cfg)
    local["_meta"] = dict(cfg["_meta"])
    base = run_dir / "artifacts"
    local["paths"] = {
        "model_dir": str(base / "models"),
        "metrics_dir": str(base / "metrics"),
        "figures_dir": str(base / "figures"),
        "logs_dir": str(base / "logs"),
        "experiments_dir": str(base / "experiments"),
        "reports_dir": str(base / "reports"),
        "alerts_dir": str(base / "alerts"),
    }
    return get_paths(local)


@pytest.fixture()
def synthetic_df():
    rng = np.random.default_rng(7)
    n = 180
    labels = np.array(["Safe", "Aggressive", "Distracted"] * (n // 3))
    frame = pd.DataFrame(
        {
            "speed_kmph": rng.normal(60, 15, n).clip(20, 120),
            "accel_x": rng.normal(1.2, 0.8, n).clip(-1, 5.5),
            "accel_y": rng.normal(0.4, 0.3, n).clip(-0.5, 1.7),
            "brake_pressure": rng.uniform(0, 100, n),
            "steering_angle": rng.normal(0, 20, n).clip(-60, 60),
            "throttle": rng.uniform(20, 100, n),
            "lane_deviation": rng.uniform(0, 2.4, n),
            "phone_usage": (labels == "Distracted").astype(int),
            "headway_distance": rng.uniform(5, 50, n),
            "reaction_time": rng.uniform(0.4, 2.0, n),
            "behavior_label": labels,
        }
    )
    return validate_dataset(frame, load_config())
