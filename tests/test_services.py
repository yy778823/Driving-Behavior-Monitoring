"""服务层与 UML 领域对象的集成测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.alerts import LEVEL_LABELS, AlertRule
from src.config import all_features, label_order
from src.data import DataSplitResult, split_dataset
from src.model import TrainedModel, train_model
from src.services import (
    AlertService,
    DataService,
    DatasetBundle,
    ModelService,
    MonitorPage,
    WSSimulator,
)
from src.wsn import SimulationResult


def _small_cfg(cfg):
    local = dict(cfg)
    local["model"] = dict(cfg["model"])
    local["model"]["n_estimators"] = 40
    local["model"]["early_stopping_rounds"] = 8
    local["model"]["num_leaves"] = 15
    return local


def test_data_service_bundle_and_split(cfg, synthetic_df, run_dir):
    source = run_dir / "synthetic.csv"
    synthetic_df.drop(columns=["sample_id"]).to_csv(source, index=False)
    service = DataService(cfg)
    bundle = service.bundle(source)

    assert isinstance(bundle, DatasetBundle)
    assert len(bundle.frame) == len(synthetic_df)
    assert isinstance(bundle.split, DataSplitResult)
    assert sum(bundle.sizes.values()) == len(synthetic_df)
    assert set(bundle.split.train["sample_id"]).isdisjoint(bundle.split.test["sample_id"])
    assert bundle.report["n_rows"] == len(synthetic_df)
    assert bundle.source.endswith("synthetic.csv")


def test_wssimulator_full_loss_preserves_missing_values(cfg, synthetic_df):
    simulator = WSSimulator(cfg)
    nodes = simulator.nodes()
    assert len(nodes) == 4
    assert sum(len(node.features) for node in nodes) == len(all_features(cfg))

    result = simulator.simulate(synthetic_df, loss_rate=1.0, seed=7)
    assert isinstance(result, SimulationResult)
    assert len(result.merged) == len(synthetic_df)
    features = all_features(cfg)
    assert result.merged[features].isna().all().all()
    assert result.stats["pdr"] == 0.0
    assert result.stats["complete_sample_rate"] == 0.0
    assert result.stats["packets_lost"] == result.stats["packets_sent"]
    assert not simulator.statistics_table(result).empty

    reliable = simulator.simulate(synthetic_df, loss_rate=0.0, seed=7)
    assert reliable.stats["pdr"] == 1.0
    assert reliable.merged[features].notna().all().all()
    assert reliable.merged["is_complete"].all()


def test_alert_rule_and_service_assessment(cfg, paths, synthetic_df):
    service = AlertService(cfg, paths)
    thresholds = service.thresholds()
    assert {"level1", "level2", "level3"} <= set(thresholds)

    rule = AlertRule(
        id="test_rule",
        field="speed_kmph",
        operator=">",
        threshold=100.0,
        severity=2,
        label="测试规则",
        message="测试消息",
    )
    assert rule.value == 100.0
    assert rule.description == "测试消息"

    row = synthetic_df.iloc[0].copy()
    row["speed_kmph"] = 120.0
    assessment = service.assess(
        row,
        {"Safe": 0.05, "Aggressive": 0.6, "Distracted": 0.35},
        rules=[rule],
    )
    assert assessment.risk_score == 0.95
    assert assessment.level == 3
    assert LEVEL_LABELS[3] in assessment.level_label
    assert "test_rule" in assessment.triggered_rules


def test_monitor_page_without_and_with_simulation(cfg, paths, synthetic_df):
    local = _small_cfg(cfg)
    split = split_dataset(synthetic_df, local)
    model, _ = train_model(split.train, split.validation, local)
    trained = TrainedModel(
        model=model,
        features=all_features(local),
        classes=label_order(local),
        trained_at="test",
        params={},
        data_summary={},
    )
    model_service = ModelService(local, paths)
    model_service._trained = trained
    alert_service = AlertService(local, paths)
    page = MonitorPage(
        local,
        model_service=model_service,
        alert_service=alert_service,
        simulator=WSSimulator(local),
    )
    record = {feature: float(split.test.iloc[0][feature]) for feature in all_features(local)}

    direct = page.evaluate(record, sample_id=123, simulate_transfer=False)
    assert direct.simulation is None
    assert len(direct.prediction) == 1
    assert np.isclose(
        direct.prediction[[f"p_{label}" for label in label_order(local)]].sum(axis=1).iloc[0],
        1.0,
        atol=1e-6,
    )
    assert len(direct.alert_record) == 1
    assert direct.assessment.feature_completeness == 1.0

    degraded = page.evaluate(
        record,
        sample_id=124,
        simulate_transfer=True,
        loss_rate=1.0,
        seed=42,
    )
    assert degraded.simulation is not None
    assert degraded.simulation.stats["pdr"] == 0.0
    assert degraded.assessment.feature_completeness == 0.0
    assert set(degraded.assessment.missing_features) == set(all_features(local))
    assert degraded.prediction["predicted_label"].notna().all()
    assert len(degraded.alert_record) == 1
