"""LightGBM 三分类模型：训练、评估、保存、加载与预测。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .config import all_features, label_order, resolve_path
from .data import (
    SplitResult,
    feature_frame,
    load_dataset,
    split_dataset,
    target_series,
)

MODEL_FILENAME = "lgbm_driver_behavior.joblib"
META_FILENAME = "model_meta.json"
MODEL_VERSION = 1


@dataclass
class TrainedModel:
    model: lgb.LGBMClassifier
    features: list[str]
    classes: list[str]
    trained_at: str
    params: dict[str, Any]
    data_summary: dict[str, Any]

    def to_bundle(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "features": list(self.features),
            "classes": list(self.classes),
            "trained_at": self.trained_at,
            "params": dict(self.params),
            "data_summary": dict(self.data_summary),
            "model_version": MODEL_VERSION,
        }


def _lgbm_params(cfg: dict[str, Any]) -> dict[str, Any]:
    raw = dict(cfg["model"])
    raw.pop("early_stopping_rounds", None)
    raw.pop("verbosity", None)
    params = {
        "objective": "multiclass",
        "num_class": len(label_order(cfg)),
        "random_state": int(cfg["project"]["seed"]),
        "n_jobs": raw.pop("n_jobs", -1),
        "verbosity": -1,
        "force_col_wise": True,
    }
    params.update(raw)
    return params


def build_model(cfg: dict[str, Any]) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**_lgbm_params(cfg))


def train_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[lgb.LGBMClassifier, dict[str, Any]]:
    """只用训练集拟合，验证集用于早停；测试集不参与任何拟合。"""

    features = all_features(cfg)
    target = cfg["data"]["target"]
    labels = label_order(cfg)

    X_train = feature_frame(train, cfg)
    y_train = target_series(train, cfg)
    X_val = feature_frame(validation, cfg)
    y_val = target_series(validation, cfg)

    model = build_model(cfg)
    early_stopping = int(cfg["model"].get("early_stopping_rounds", 60))
    callbacks = [lgb.log_evaluation(period=0)]
    if early_stopping > 0:
        callbacks.append(lgb.early_stopping(early_stopping, verbose=False))

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=callbacks,
    )

    best_iteration = int(getattr(model, "best_iteration_", 0) or 0)
    history = {
        "best_iteration": best_iteration,
        "n_estimators_configured": int(cfg["model"]["n_estimators"]),
        "early_stopping_rounds": early_stopping,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "classes": [str(c) for c in model.classes_],
        "expected_labels": labels,
    }
    if not set(model.classes_) <= set(labels):
        raise RuntimeError(f"模型类别 {model.classes_} 与配置标签 {labels} 不一致")
    return model, history


def predict_proba_frame(
    model: lgb.LGBMClassifier | TrainedModel,
    df: pd.DataFrame,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """输出预测类别与各类别概率；允许特征含 NaN。"""

    if isinstance(model, TrainedModel):
        estimator = model.model
        features = features or model.features
    else:
        estimator = model
        if features is None:
            raise ValueError("直接传入 estimator 时必须提供 features")
    X = df[features].apply(pd.to_numeric, errors="coerce").astype("float64")
    proba = estimator.predict_proba(X)
    classes = [str(c) for c in estimator.classes_]
    out = pd.DataFrame(index=df.index)
    if "sample_id" in df.columns:
        out["sample_id"] = df["sample_id"].astype(int).values
    out["predicted_label"] = [classes[int(i)] for i in np.argmax(proba, axis=1)]
    for index, label in enumerate(classes):
        out[f"p_{label}"] = proba[:, index].astype(float)
    for label in label_order_from(classes):
        column = f"p_{label}"
        if column not in out.columns:
            out[column] = 0.0
    out["risk_score"] = out["p_Aggressive"] + out["p_Distracted"]
    return out


def label_order_from(classes: list[str]) -> list[str]:
    preferred = ["Safe", "Aggressive", "Distracted"]
    return [label for label in preferred if label in classes] + [
        label for label in classes if label not in preferred
    ]


def compute_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    labels: list[str],
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度不一致")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "per_class_recall": {
            label: float(recall[i]) for i, label in enumerate(labels)
        },
        "confusion_matrix": matrix.astype(int).tolist(),
        "labels": list(labels),
        "classification_report": {
            key: (
                {str(k): float(v) for k, v in value.items()}
                if isinstance(value, dict)
                else float(value)
            )
            for key, value in report.items()
        },
    }


def evaluate_model(
    model: lgb.LGBMClassifier | TrainedModel,
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    features = model.features if isinstance(model, TrainedModel) else all_features(cfg)
    prediction = predict_proba_frame(model, df, features)
    y_true = target_series(df, cfg)
    return compute_metrics(y_true, prediction["predicted_label"], label_order(cfg))


def metrics_table(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for label in metrics["labels"]:
        row = metrics["per_class"][label]
        rows.append(
            {
                "类别": label,
                "Precision": row["precision"],
                "Recall": row["recall"],
                "F1": row["f1"],
                "Support": row["support"],
            }
        )
    rows.append(
        {
            "类别": "Macro 平均",
            "Precision": metrics["precision_macro"],
            "Recall": metrics["recall_macro"],
            "F1": metrics["f1_macro"],
            "Support": metrics["n_samples"],
        }
    )
    rows.append(
        {
            "类别": "Accuracy",
            "Precision": np.nan,
            "Recall": np.nan,
            "F1": metrics["accuracy"],
            "Support": metrics["n_samples"],
        }
    )
    return pd.DataFrame(rows)


def feature_importance_frame(model: lgb.LGBMClassifier, features: list[str]) -> pd.DataFrame:
    importances = np.asarray(model.feature_importances_, dtype=float)
    gains = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
    frame = pd.DataFrame(
        {"feature": features, "split_importance": importances, "gain_importance": gains}
    )
    frame["gain_pct"] = frame["gain_importance"] / max(frame["gain_importance"].sum(), 1e-12) * 100
    return frame.sort_values("gain_importance", ascending=False).reset_index(drop=True)


def save_model(
    model: lgb.LGBMClassifier,
    cfg: dict[str, Any],
    paths: dict[str, Path],
    metrics: dict[str, Any] | None = None,
    history: dict[str, Any] | None = None,
    data_summary: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    model_dir = paths["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    trained = TrainedModel(
        model=model,
        features=all_features(cfg),
        classes=[str(c) for c in model.classes_],
        trained_at=trained_at,
        params=_lgbm_params(cfg),
        data_summary=data_summary or {},
    )
    model_path = model_dir / MODEL_FILENAME
    joblib.dump(trained.to_bundle(), model_path)

    meta = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "features": trained.features,
        "classes": trained.classes,
        "params": trained.params,
        "history": history or {},
        "data_summary": trained.data_summary,
        "test_metrics": metrics or {},
        "seed": int(cfg["project"]["seed"]),
        "note": "LightGBM 原生处理缺失值；预处理器未在测试集上拟合。",
    }
    meta_path = model_dir / META_FILENAME
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return model_path, meta_path


def load_model(path: str | Path) -> TrainedModel:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"模型文件不存在：{path}。请先在“模型训练与评估”页面训练模型，"
            "或运行 python scripts/train_model.py。"
        )
    bundle = joblib.load(path)
    if isinstance(bundle, TrainedModel):
        return bundle
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"无法识别的模型文件：{path}")
    return TrainedModel(
        model=bundle["model"],
        features=list(bundle["features"]),
        classes=list(bundle["classes"]),
        trained_at=bundle.get("trained_at", ""),
        params=bundle.get("params", {}),
        data_summary=bundle.get("data_summary", {}),
    )


def load_model_from_config(cfg: dict[str, Any]) -> TrainedModel:
    model_path = resolve_path(cfg, "paths.model_dir") / MODEL_FILENAME
    return load_model(model_path)


def model_status(cfg: dict[str, Any]) -> dict[str, Any]:
    model_path = resolve_path(cfg, "paths.model_dir") / MODEL_FILENAME
    meta_path = resolve_path(cfg, "paths.model_dir") / META_FILENAME
    status: dict[str, Any] = {
        "exists": model_path.exists(),
        "model_path": str(model_path),
        "meta_path": str(meta_path),
        "meta": None,
    }
    if meta_path.exists():
        try:
            status["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            status["meta"] = None
    return status


def train_from_config(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    save: bool = True,
    split: SplitResult | None = None,
) -> tuple[TrainedModel, dict[str, Any], SplitResult]:
    """完整训练入口：加载 -> 划分 -> 训练 -> 评估 -> 保存。

    ``split`` 可由 DataService 传入，保证页面、实验与命令行使用同一份划分。
    """

    if split is None:
        df = load_dataset(cfg)
        split = split_dataset(df, cfg)
    else:
        df = pd.concat(
            [split.train, split.validation, split.test], ignore_index=True
        ).sort_values("sample_id").reset_index(drop=True)
    model, history = train_model(split.train, split.validation, cfg)

    train_metrics = evaluate_model(model, split.train, cfg)
    val_metrics = evaluate_model(model, split.validation, cfg)
    test_metrics = evaluate_model(model, split.test, cfg)

    data_summary = {
        "n_rows": int(len(df)),
        "split_sizes": split.sizes(),
        "split_seed": split.seed,
        "train_class_counts": {
            str(k): int(v) for k, v in split.train[cfg["data"]["target"]].value_counts().items()
        },
        "validation_class_counts": {
            str(k): int(v)
            for k, v in split.validation[cfg["data"]["target"]].value_counts().items()
        },
        "test_class_counts": {
            str(k): int(v) for k, v in split.test[cfg["data"]["target"]].value_counts().items()
        },
        "dataset_path": str(resolve_path(cfg, "data.csv_path")),
    }

    trained = TrainedModel(
        model=model,
        features=all_features(cfg),
        classes=[str(c) for c in model.classes_],
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        params=_lgbm_params(cfg),
        data_summary=data_summary,
    )
    if save:
        save_model(
            model,
            cfg,
            paths,
            metrics=test_metrics,
            history=history,
            data_summary=data_summary,
        )
        metrics_payload = {
            "trained_at": trained.trained_at,
            "split_sizes": split.sizes(),
            "seed": split.seed,
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
            "lightgbm_best_iteration": history["best_iteration"],
        }
        metrics_path = paths["metrics_dir"] / "model_metrics.json"
        metrics_path.write_text(
            json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        from .plotting import save_confusion_matrix, save_feature_importance, save_class_distribution

        save_confusion_matrix(
            test_metrics, paths["figures_dir"] / "confusion_matrix_test.png", title="Test set confusion matrix"
        )
        save_feature_importance(
            feature_importance_frame(model, trained.features),
            paths["figures_dir"] / "feature_importance.png",
        )
        save_class_distribution(
            df, cfg, paths["figures_dir"] / "class_distribution.png"
        )

        # 三级告警阈值只使用验证集校准，测试集不参与
        from .alerts import calibrate_and_save

        calibrate_and_save(trained, split.validation, cfg, paths)
    return trained, {"train": train_metrics, "validation": val_metrics, "test": test_metrics}, split
