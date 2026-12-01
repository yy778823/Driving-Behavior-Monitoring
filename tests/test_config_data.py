"""配置与数据处理测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import all_features, feature_groups, label_order, load_config
from src.data import (
    DataValidationError,
    dataset_report,
    feature_frame,
    split_dataset,
    validate_dataset,
)


def test_config_features_and_groups(cfg):
    features = all_features(cfg)
    assert len(features) == 10
    groups = feature_groups(cfg)
    assert set(groups) == {"motion", "operation", "road", "state"}
    grouped = [name for group in groups.values() for name in group["features"]]
    assert sorted(grouped) == sorted(features)
    assert len(grouped) == len(set(grouped)), "每个特征必须且只能属于一个节点"
    assert label_order(cfg) == ["Safe", "Aggressive", "Distracted"]


def test_split_is_disjoint_and_stratified(synthetic_df, cfg):
    split = split_dataset(synthetic_df, cfg)
    assert len(split.train) + len(split.validation) + len(split.test) == len(synthetic_df)
    train_ids = set(split.train["sample_id"])
    val_ids = set(split.validation["sample_id"])
    test_ids = set(split.test["sample_id"])
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)
    assert set(split.test["behavior_label"]) == set(label_order(cfg))
    assert split.seed == cfg["project"]["seed"]


def test_validate_rejects_missing_columns(synthetic_df, cfg):
    broken = synthetic_df.drop(columns=["headway_distance"])
    with pytest.raises(DataValidationError, match="缺少必需字段"):
        validate_dataset(broken, cfg)


def test_validate_rejects_unknown_label(synthetic_df, cfg):
    broken = synthetic_df.copy()
    broken.loc[0, "behavior_label"] = "Unknown"
    with pytest.raises(DataValidationError, match="未知标签"):
        validate_dataset(broken, cfg)


def test_validate_rejects_non_numeric_feature(synthetic_df, cfg):
    broken = synthetic_df.copy()
    broken["speed_kmph"] = broken["speed_kmph"].astype(object)
    broken.loc[3, "speed_kmph"] = "fast"
    with pytest.raises(DataValidationError, match="非数值"):
        validate_dataset(broken, cfg)


def test_dataset_report_contains_actual_counts(synthetic_df, cfg):
    report = dataset_report(synthetic_df, cfg, source="pytest")
    assert report["source"] == "pytest"
    assert report["n_rows"] == len(synthetic_df)
    assert report["class_counts"]["Safe"] == 60
    assert report["missing_total"] == 0
    assert report["duplicate_rows"] == 0
    assert len(report["describe"]) == 10
    assert len(report["outliers"]) == 10


def test_feature_frame_keeps_nan(synthetic_df, cfg):
    frame = synthetic_df.copy()
    frame.loc[0, "speed_kmph"] = float("nan")
    X = feature_frame(frame, cfg)
    assert X["speed_kmph"].isna().sum() == 1
    assert X.shape == (len(frame), 10)
    assert isinstance(X, pd.DataFrame)
