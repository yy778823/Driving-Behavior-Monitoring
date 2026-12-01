"""LightGBM 训练、预测、缺失值处理与模型持久化测试。"""

from __future__ import annotations

import numpy as np

from src.config import all_features, load_config, label_order
from src.data import split_dataset
from src.model import (
    evaluate_model,
    feature_importance_frame,
    load_model,
    predict_proba_frame,
    save_model,
    train_model,
)


def _small_cfg():
    cfg = load_config()
    cfg["model"]["n_estimators"] = 40
    cfg["model"]["early_stopping_rounds"] = 8
    cfg["model"]["num_leaves"] = 15
    return cfg


def test_train_predict_and_metrics(synthetic_df):
    cfg = _small_cfg()
    split = split_dataset(synthetic_df, cfg)
    model, history = train_model(split.train, split.validation, cfg)
    assert history["train_rows"] == len(split.train)
    assert model.best_iteration_ > 0

    prediction = predict_proba_frame(model, split.test, all_features(cfg))
    assert len(prediction) == len(split.test)
    assert list(prediction["predicted_label"]) and set(prediction["predicted_label"]) <= set(label_order(cfg))
    probability_columns = [f"p_{label}" for label in label_order(cfg)]
    np.testing.assert_allclose(prediction[probability_columns].sum(axis=1).to_numpy(), 1.0, atol=1e-6)
    assert prediction["risk_score"].between(0, 1).all()

    metrics = evaluate_model(model, split.test, cfg)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1_macro"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 3
    assert sum(sum(row) for row in metrics["confusion_matrix"]) == len(split.test)
    assert set(metrics["per_class_recall"]) == set(label_order(cfg))

    importance = feature_importance_frame(model, all_features(cfg))
    assert len(importance) == 10
    assert importance["gain_importance"].sum() > 0


def test_prediction_survives_missing_features(synthetic_df):
    cfg = _small_cfg()
    split = split_dataset(synthetic_df, cfg)
    model, _ = train_model(split.train, split.validation, cfg)

    degraded = split.test.copy()
    features = all_features(cfg)
    for position in range(0, len(degraded), 3):
        degraded.loc[degraded.index[position], features[position % len(features)]] = np.nan
    assert degraded[features].isna().any().any()

    prediction = predict_proba_frame(model, degraded, features)
    assert prediction["predicted_label"].notna().all()
    probability_columns = [f"p_{label}" for label in label_order(cfg)]
    assert np.isfinite(prediction[probability_columns].to_numpy()).all()


def test_save_and_load_model_roundtrip(synthetic_df, cfg, paths):
    local = _small_cfg()
    split = split_dataset(synthetic_df, local)
    model, _ = train_model(split.train, split.validation, local)
    save_model(model, local, paths, metrics={"accuracy": 0.5}, history={"best_iteration": 1})

    loaded = load_model(paths["model_dir"] / "lgbm_driver_behavior.joblib")
    assert loaded.features == all_features(local)
    assert set(loaded.classes) == set(label_order(local))
    original = predict_proba_frame(model, split.test, all_features(local))
    restored = predict_proba_frame(loaded, split.test)
    np.testing.assert_allclose(
        original["p_Aggressive"].to_numpy(), restored["p_Aggressive"].to_numpy(), atol=1e-9
    )
    np.testing.assert_array_equal(
        original["predicted_label"].to_numpy(), restored["predicted_label"].to_numpy()
    )
