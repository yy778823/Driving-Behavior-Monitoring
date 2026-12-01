"""实时控制台引擎的单元测试：动力学、风险分级与逐帧编排。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.realtime import (
    FEATURES,
    VehicleState,
    level_from_risk,
    step_dynamics,
)


def test_vehicle_state_frame_has_all_features() -> None:
    state = VehicleState()
    frame = state.to_frame(sample_id=123)
    assert list(frame.columns) == ["sample_id", *FEATURES]
    assert int(frame.iloc[0]["sample_id"]) == 123
    assert frame.iloc[0]["speed_kmph"] == 60.0


def test_step_dynamics_accelerates_then_brakes() -> None:
    state = VehicleState(speed_kmph=60.0)
    start = state.speed_kmph
    for _ in range(10):
        step_dynamics(state, pedal="accelerate", rng=np.random.default_rng(42))
    assert state.speed_kmph > start
    assert state.throttle > 60
    peak = state.speed_kmph

    for _ in range(20):
        step_dynamics(state, pedal="brake", rng=np.random.default_rng(42))
    assert state.speed_kmph < peak
    assert state.brake_pressure > 50


def test_phone_usage_raises_reaction_time() -> None:
    state = VehicleState()
    step_dynamics(state, pedal="coast", phone=True, rng=np.random.default_rng(1))
    assert state.phone_usage == 1
    assert state.reaction_time > 1.2


def test_level_from_risk_boundaries() -> None:
    thresholds = {"level1": 0.4, "level2": 0.6, "level3": 0.8}
    assert level_from_risk(0.2, thresholds) == 0
    assert level_from_risk(0.4, thresholds) == 1
    assert level_from_risk(0.6, thresholds) == 2
    assert level_from_risk(0.9, thresholds) == 3


def _stub_predict(frame: pd.DataFrame, trained=None) -> pd.DataFrame:
    """固定返回 Distracted 概率，隔离 LightGBM，只测逐帧编排。"""

    sample_ids = frame["sample_id"].astype(int).tolist()
    return pd.DataFrame(
        {
            "sample_id": sample_ids,
            "predicted_label": ["Distracted"] * len(frame),
            "p_Safe": [0.05] * len(frame),
            "p_Aggressive": [0.25] * len(frame),
            "p_Distracted": [0.70] * len(frame),
            "risk_score": [0.95] * len(frame),
        }
    )


def test_engine_wires_dynamics_simulation_model_and_alerts(cfg, paths, monkeypatch) -> None:
    from src.realtime import RealtimeEngine

    engine = RealtimeEngine(cfg, paths)
    monkeypatch.setattr(engine.model_service, "load", lambda force=False: object())
    monkeypatch.setattr(engine.model_service, "predict", _stub_predict)

    first = engine.step(pedal="accelerate", loss_rate=0.0, seed=42)
    second = engine.step(pedal="accelerate", loss_rate=0.0, seed=42)

    assert second.tick == 2
    assert second.state.speed_kmph > 60.0
    assert second.risk_score > 0.8
    # 升档需要连续 2 帧，第二帧才进入三级告警。
    assert second.level == 3
    assert second.level_label == "三级告警"
    assert second.pdr == 1.0
    assert second.completeness == 1.0
    assert engine.last_alert_record is not None
    assert len(engine.last_alert_record) == 1
    assert engine.events, "等级变化应写入事件日志"


def test_engine_keeps_nan_when_packets_lost(cfg, paths, monkeypatch) -> None:
    from src.realtime import RealtimeEngine

    engine = RealtimeEngine(cfg, paths)
    monkeypatch.setattr(engine.model_service, "load", lambda force=False: object())
    monkeypatch.setattr(engine.model_service, "predict", _stub_predict)

    frame = engine.step(pedal="coast", loss_rate=1.0, seed=7)
    assert frame.pdr == 0.0
    assert frame.completeness == 0.0
    assert len(frame.missing_features) == len(FEATURES)
    assert frame.packets_lost == 4
    assert frame.packets_sent == 4
