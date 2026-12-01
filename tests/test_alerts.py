"""风险评分、阈值校准、三级告警与告警日志测试。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.alerts import (
    AlertLog,
    assess_dataframe,
    assess_record,
    calibrate_thresholds,
    load_thresholds,
    save_thresholds,
    thresholds_table,
)
from src.config import all_features, get_paths, label_order


def _validation_prediction(n=300, seed=11):
    rng = np.random.default_rng(seed)
    labels = np.array(["Safe"] * (n // 3) + ["Aggressive"] * (n // 3) + ["Distracted"] * (n - 2 * (n // 3)))
    risky = labels != "Safe"
    scores = np.where(risky, rng.uniform(0.45, 1.0, n), rng.uniform(0.0, 0.45, n))
    prediction = pd.DataFrame(
        {
            "sample_id": np.arange(n),
            "predicted_label": labels,
            "p_Safe": 1 - scores,
            "p_Aggressive": scores * 0.6,
            "p_Distracted": scores * 0.4,
        }
    )
    prediction["risk_score"] = prediction["p_Aggressive"] + prediction["p_Distracted"]
    return prediction, labels


def test_risk_score_is_sum_of_risky_probabilities(synthetic_df, cfg):
    row = synthetic_df.iloc[0]
    probabilities = {"Safe": 0.2, "Aggressive": 0.3, "Distracted": 0.5}
    assessment = assess_record(row, probabilities, {"level1": 0.3, "level2": 0.6, "level3": 0.9}, cfg)
    assert assessment.risk_score == 0.8
    assert assessment.model_level == 2
    assert assessment.level >= assessment.model_level


def test_calibrated_thresholds_are_monotonic(cfg):
    prediction, labels = _validation_prediction()
    result = calibrate_thresholds(prediction, labels, cfg)
    assert result["source"] == "validation_calibration"
    assert result["calibration_split"] == "validation"
    assert result["level1"] <= result["level2"] <= result["level3"]
    assert 0.0 <= result["level1"] <= 1.0
    assert len(result["calibration"]) == 3
    table = thresholds_table(result)
    assert list(table["等级"]) == ["一级提醒", "二级预警", "三级告警"]
    assert table["风险阈值"].is_monotonic_increasing


def test_threshold_save_load_and_fallback(cfg, paths):
    prediction, labels = _validation_prediction()
    payload = calibrate_thresholds(prediction, labels, cfg)
    path = save_thresholds(payload, paths)
    assert path.exists()
    loaded = load_thresholds(cfg, paths)
    assert loaded["level2"] == payload["level2"]
    assert loaded["source"] == "validation_calibration"

    fallback_paths = dict(paths)
    fallback_paths["model_dir"] = paths["model_dir"] / "missing"
    fallback_paths["model_dir"].mkdir(parents=True, exist_ok=True)
    fallback = load_thresholds(cfg, fallback_paths)
    assert fallback["source"] == "fallback_not_calibrated"
    assert fallback["level1"] < fallback["level3"]


def test_rule_triggers_alert_and_missing_rule_is_unavailable(synthetic_df, cfg):
    row = synthetic_df.iloc[0].copy()
    row["phone_usage"] = 1.0
    row["speed_kmph"] = 130.0
    row["brake_pressure"] = 95.0
    row["headway_distance"] = np.nan
    thresholds = {"level1": 0.9, "level2": 0.95, "level3": 0.99}
    assessment = assess_record(
        row, {"Safe": 0.05, "Aggressive": 0.45, "Distracted": 0.5}, thresholds, cfg
    )
    assert assessment.risk_score == 0.95
    assert assessment.model_level == 2
    assert assessment.rule_level == 3
    assert assessment.level == 3
    assert "phone_use" in assessment.triggered_rules
    assert "overspeed" in assessment.triggered_rules
    assert "harsh_braking" in assessment.triggered_rules
    assert "close_headway" in assessment.unavailable_rules
    assert "headway_distance" in assessment.missing_features
    assert assessment.feature_completeness == 0.9


def test_assess_dataframe_outputs_and_alert_log(synthetic_df, cfg, paths):
    prediction = pd.DataFrame(
        {
            "sample_id": synthetic_df["sample_id"],
            "predicted_label": ["Aggressive"] * len(synthetic_df),
            "p_Safe": 0.1,
            "p_Aggressive": 0.6,
            "p_Distracted": 0.3,
        }
    )
    thresholds = {"level1": 0.2, "level2": 0.4, "level3": 0.8}
    alerts = assess_dataframe(synthetic_df, prediction, thresholds, cfg, source="pytest")
    assert len(alerts) == len(synthetic_df)
    assert {"sample_id", "risk_score", "alert_level", "alert_label", "missing_count"} <= set(alerts.columns)
    assert alerts["alert_level"].between(0, 3).all()
    assert alerts["risk_score"].between(0, 1).all()

    log = AlertLog(paths["alerts_dir"] / "pytest_alerts.csv")
    log.append(alerts)
    loaded = log.load()
    assert len(loaded) == len(alerts)
    assert (loaded["source"] == "pytest").all()
    filtered = log.filter(min_level=2)
    assert len(filtered) <= len(alerts)
    assert (pd.to_numeric(filtered["alert_level"]) >= 2).all()
    export_path = log.export(paths["alerts_dir"] / "pytest_export.csv")
    assert export_path.exists()
    assert len(pd.read_csv(export_path)) == len(alerts)


def test_incomplete_alert_log_filter(synthetic_df, cfg, paths):
    prediction = pd.DataFrame(
        {
            "sample_id": synthetic_df["sample_id"],
            "predicted_label": ["Safe"] * len(synthetic_df),
            "p_Safe": 0.8,
            "p_Aggressive": 0.1,
            "p_Distracted": 0.1,
        }
    )
    degraded = synthetic_df.copy()
    degraded.loc[degraded.index[:5], "speed_kmph"] = np.nan
    alerts = assess_dataframe(degraded, prediction, {"level1": 0.4, "level2": 0.6, "level3": 0.8}, cfg)
    log = AlertLog(paths["alerts_dir"] / "incomplete.csv")
    log.append(alerts)
    incomplete = log.filter(only_incomplete=True)
    assert len(incomplete) == 5
    assert json.loads(json.dumps(alerts.iloc[0].to_dict(), default=str))["sample_id"] == int(
        synthetic_df.iloc[0]["sample_id"]
    )
