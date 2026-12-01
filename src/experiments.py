"""三个可复现实验：分类效果、丢包鲁棒性、缺失值与告警。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .alerts import (
    AlertLog,
    assess_dataframe,
    load_thresholds,
    thresholds_table,
)
from .config import all_features, label_order, snapshot_config
from .data import load_dataset, split_dataset
from .model import (
    compute_metrics,
    evaluate_model,
    feature_importance_frame,
    load_model_from_config,
    metrics_table,
    predict_proba_frame,
    train_from_config,
)
from .plotting import (
    save_confusion_matrix,
    save_feature_importance,
    save_loss_rate_comparison,
)
from .wsn import simulate_dataframe

Progress = Callable[[int, int, str], None] | None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_trained(cfg: dict[str, Any], paths: dict[str, Path], trained: Any = None):
    if trained is not None:
        return trained
    try:
        return load_model_from_config(cfg)
    except FileNotFoundError:
        trained, _, _ = train_from_config(cfg, paths)
        return trained


def _recall_columns(metrics: dict[str, Any], labels: list[str]) -> dict[str, float]:
    return {f"recall_{label}": float(metrics["per_class_recall"][label]) for label in labels}


def run_experiment_1(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    trained: Any = None,
    dataset: pd.DataFrame | None = None,
    save: bool = True,
    progress: Progress = None,
) -> dict[str, Any]:
    """实验一：测试集分类效果。"""

    labels = label_order(cfg)
    if progress:
        progress(1, 4, "加载数据与模型")
    df = dataset if dataset is not None else load_dataset(cfg)
    split = split_dataset(df, cfg)
    trained = _resolve_trained(cfg, paths, trained)

    if progress:
        progress(2, 4, "在测试集上评估")
    test_metrics = evaluate_model(trained, split.test, cfg)
    validation_metrics = evaluate_model(trained, split.validation, cfg)

    rows = []
    for split_name, metrics in (("validation", validation_metrics), ("test", test_metrics)):
        row = {
            "split": split_name,
            "n_samples": metrics["n_samples"],
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
        }
        row.update(_recall_columns(metrics, labels))
        rows.append(row)
    summary = pd.DataFrame(rows)

    if save:
        exp_dir = Path(paths["experiments_dir"])
        exp_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(exp_dir / "exp1_classification_metrics.csv", index=False, encoding="utf-8-sig")
        metrics_table(test_metrics).to_csv(
            exp_dir / "exp1_test_per_class_metrics.csv", index=False, encoding="utf-8-sig"
        )
        payload = {
            "experiment": "exp1_classification",
            "generated_at": _now(),
            "seed": int(cfg["project"]["seed"]),
            "split_sizes": split.sizes(),
            "validation": validation_metrics,
            "test": test_metrics,
            "config_snapshot": snapshot_config(cfg),
        }
        (exp_dir / "exp1_classification.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        save_confusion_matrix(
            test_metrics,
            Path(paths["figures_dir"]) / "exp1_confusion_matrix_test.png",
            title="Experiment 1 - test set confusion matrix",
        )
        save_feature_importance(
            feature_importance_frame(trained.model, trained.features),
            Path(paths["figures_dir"]) / "exp1_feature_importance.png",
        )

    if progress:
        progress(4, 4, "实验一完成")
    return {
        "summary": summary,
        "test": test_metrics,
        "validation": validation_metrics,
        "split_sizes": split.sizes(),
    }


def run_experiment_2(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    trained: Any = None,
    loss_rates: list[float] | None = None,
    seeds: list[int] | None = None,
    save: bool = True,
    progress: Progress = None,
) -> dict[str, Any]:
    """实验二：不同丢包率下的鲁棒性。

    每个丢包率使用多个网络随机种子，测试集保持固定；同一模型、同一测试样本，
    只改变网络丢包与时延，因此指标变化可归因于网络造成的特征缺失。
    """

    labels = label_order(cfg)
    rates = [float(r) for r in (loss_rates or cfg["wsn"]["loss_rates"])]
    seed_list = [int(s) for s in (seeds or cfg["wsn"]["seeds"])]
    if progress:
        progress(0, 1, "准备测试集")
    df = load_dataset(cfg)
    split = split_dataset(df, cfg)
    trained = _resolve_trained(cfg, paths, trained)
    thresholds = load_thresholds(cfg, paths)

    test = split.test.reset_index(drop=True)
    raw_rows: list[dict[str, Any]] = []
    alert_samples: dict[float, pd.DataFrame] = {}
    total = len(rates) * len(seed_list)
    done = 0

    for rate in rates:
        for seed in seed_list:
            done += 1
            if progress:
                progress(done, total, f"丢包率 {rate * 100:.0f}%（种子 {seed}）")
            result = simulate_dataframe(test, cfg, loss_rate=rate, seed=seed)
            prediction = predict_proba_frame(trained, result.merged)
            metrics = compute_metrics(
                test[cfg["data"]["target"]].astype(str).tolist(),
                prediction["predicted_label"].astype(str).tolist(),
                labels,
            )
            alerts = assess_dataframe(
                result.merged,
                prediction,
                thresholds,
                cfg,
                source="experiment2",
                loss_rate=rate,
                seed=seed,
            )
            level_counts = alerts["alert_level"].value_counts().to_dict()
            row = {
                "loss_rate": rate,
                "seed": seed,
                "n_samples": metrics["n_samples"],
                "pdr": result.stats["pdr"],
                "actual_loss_rate": result.stats["actual_loss_rate"],
                "avg_delay_ms": result.stats["avg_delay_ms"],
                "complete_sample_rate": result.stats["complete_sample_rate"],
                "mean_feature_completeness": result.stats["mean_feature_completeness"],
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["f1_macro"],
            }
            row.update(_recall_columns(metrics, labels))
            for level in range(4):
                row[f"alert_level{level}_rate"] = level_counts.get(level, 0) / len(alerts)
            raw_rows.append(row)
            if rate == max(rates):
                alert_samples[rate] = alerts

    raw = pd.DataFrame(raw_rows)
    metric_columns = [
        "pdr",
        "actual_loss_rate",
        "avg_delay_ms",
        "complete_sample_rate",
        "mean_feature_completeness",
        "accuracy",
        "macro_f1",
        *[f"recall_{label}" for label in labels],
        *[f"alert_level{level}_rate" for level in range(4)],
    ]
    grouped = raw.groupby("loss_rate", as_index=False)[metric_columns].agg(["mean", "std"])
    grouped.columns = [
        "_".join([str(part) for part in column if part]).strip("_")
        for column in grouped.columns.to_flat_index()
    ]
    grouped = grouped.rename(columns={"loss_rate_": "loss_rate"})
    grouped.insert(1, "n_runs", raw.groupby("loss_rate").size().to_numpy())

    if save:
        exp_dir = Path(paths["experiments_dir"])
        exp_dir.mkdir(parents=True, exist_ok=True)
        raw.to_csv(exp_dir / "exp2_packet_loss_raw.csv", index=False, encoding="utf-8-sig")
        grouped.to_csv(exp_dir / "exp2_packet_loss_summary.csv", index=False, encoding="utf-8-sig")
        threshold_frame = thresholds_table(thresholds)
        threshold_frame.to_csv(
            exp_dir / "exp2_alert_thresholds.csv", index=False, encoding="utf-8-sig"
        )
        if alert_samples:
            highest = max(alert_samples)
            alert_samples[highest].head(500).to_csv(
                exp_dir / "exp2_sample_alerts_highest_loss.csv",
                index=False,
                encoding="utf-8-sig",
            )
        save_loss_rate_comparison(
            grouped,
            ["pdr", "avg_delay_ms", "complete_sample_rate", "macro_f1"]
            + [f"recall_{label}" for label in labels],
            Path(paths["figures_dir"]) / "exp2_packet_loss_robustness.png",
        )
        payload = {
            "experiment": "exp2_packet_loss",
            "generated_at": _now(),
            "seed": int(cfg["project"]["seed"]),
            "loss_rates": rates,
            "network_seeds": seed_list,
            "n_test_samples": int(len(test)),
            "summary": grouped.to_dict(orient="records"),
            "config_snapshot": snapshot_config(cfg),
        }
        (exp_dir / "exp2_packet_loss.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )

    if progress:
        progress(total, total, "实验二完成")
    return {"raw": raw, "summary": grouped, "thresholds": thresholds}


def run_experiment_3(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    trained: Any = None,
    n_samples: int = 600,
    save: bool = True,
    progress: Progress = None,
) -> dict[str, Any]:
    """实验三：缺失值处理、预测、三级告警、日志与导出。"""

    labels = label_order(cfg)
    df = load_dataset(cfg)
    split = split_dataset(df, cfg)
    trained = _resolve_trained(cfg, paths, trained)
    thresholds = load_thresholds(cfg, paths)
    test = split.test.reset_index(drop=True).head(n_samples).copy()
    test["sample_id"] = range(len(test))

    scenarios = [
        {"name": "无丢包", "loss_rate": 0.0, "force_drop_nodes": [], "seed": 42},
        {"name": "20% 随机丢包", "loss_rate": 0.20, "force_drop_nodes": [], "seed": 42},
        {
            "name": "20% 丢包 + N4 驾驶状态节点故障",
            "loss_rate": 0.20,
            "force_drop_nodes": ["N4"],
            "seed": 43,
        },
    ]
    exp_dir = Path(paths["experiments_dir"])
    alert_log_path = exp_dir / "exp3_alert_log.csv"
    if save and alert_log_path.exists():
        alert_log_path.unlink()
    log = AlertLog(alert_log_path)

    rows: list[dict[str, Any]] = []
    all_alerts = []
    for index, scenario in enumerate(scenarios, start=1):
        if progress:
            progress(index, len(scenarios), scenario["name"])
        result = simulate_dataframe(
            test,
            cfg,
            loss_rate=scenario["loss_rate"],
            seed=scenario["seed"],
            force_drop_nodes=scenario["force_drop_nodes"],
        )
        prediction = predict_proba_frame(trained, result.merged)
        alerts = assess_dataframe(
            result.merged,
            prediction,
            thresholds,
            cfg,
            source="experiment3",
            loss_rate=scenario["loss_rate"],
            seed=scenario["seed"],
        )
        if save:
            alerts.to_csv(
                exp_dir / f"exp3_alerts_{index}_{scenario['name'].replace(' ', '_')}.csv",
                index=False,
                encoding="utf-8-sig",
            )
            log.append(alerts)
        all_alerts.append(alerts.assign(scenario=scenario["name"]))
        level_counts = alerts["alert_level"].value_counts().to_dict()
        metrics = compute_metrics(
            test[cfg["data"]["target"]].astype(str).tolist(),
            prediction["predicted_label"].astype(str).tolist(),
            labels,
        )
        rows.append(
            {
                "scenario": scenario["name"],
                "loss_rate": scenario["loss_rate"],
                "forced_drop_nodes": ", ".join(scenario["force_drop_nodes"]) or "无",
                "seed": scenario["seed"],
                "n_samples": len(alerts),
                "pdr": result.stats["pdr"],
                "avg_delay_ms": result.stats["avg_delay_ms"],
                "complete_sample_rate": result.stats["complete_sample_rate"],
                "mean_missing_features": result.stats["avg_missing_features"],
                "incomplete_samples": int((~result.merged["is_complete"]).sum()),
                "predictions_made": int(len(prediction)),
                "prediction_success_rate": float(len(prediction) / len(test)),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["f1_macro"],
                "level0": level_counts.get(0, 0),
                "level1": level_counts.get(1, 0),
                "level2": level_counts.get(2, 0),
                "level3": level_counts.get(3, 0),
                "alerts_total": int((alerts["alert_level"] > 0).sum()),
                "rule_triggered_samples": int((alerts["triggered_rules"] != "").sum()),
            }
        )

    summary = pd.DataFrame(rows)
    export_path = exp_dir / "exp3_alert_log_export.csv"
    if save:
        exp_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(exp_dir / "exp3_missing_and_alerts.csv", index=False, encoding="utf-8-sig")
        log.export(export_path)
        payload = {
            "experiment": "exp3_missing_and_alerts",
            "generated_at": _now(),
            "n_samples": int(len(test)),
            "scenarios": rows,
            "thresholds": {key: thresholds[key] for key in ("level1", "level2", "level3")},
            "alert_log_path": str(alert_log_path),
            "alert_export_path": str(export_path),
            "note": "丢包后的缺失特征保持 NaN，未用原始数据回填；LightGBM 原生处理缺失值。",
            "config_snapshot": snapshot_config(cfg),
        }
        (exp_dir / "exp3_missing_and_alerts.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )

    if progress:
        progress(len(scenarios), len(scenarios), "实验三完成")
    return {
        "summary": summary,
        "alerts": pd.concat(all_alerts, ignore_index=True),
        "alert_log_path": alert_log_path,
        "export_path": export_path,
    }


def write_experiment_manifest(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    split: Any,
    model_metrics: dict[str, Any] | None,
    selected: list[str] | None = None,
) -> Path:
    """写入实验配置快照与产物索引，便于复现与核对。"""

    manifest = {
        "generated_at": _now(),
        "project_seed": int(cfg["project"]["seed"]),
        "dataset": str(Path(cfg["_meta"]["root"]) / cfg["data"]["csv_path"]),
        "split_sizes": split.sizes(),
        "selected_experiments": selected or ["1", "2", "3"],
        "test_metrics": (model_metrics or {}).get("test", {}),
        "artifacts": {
            "exp1_summary": "artifacts/experiments/exp1_classification_metrics.csv",
            "exp1_json": "artifacts/experiments/exp1_classification.json",
            "exp2_summary": "artifacts/experiments/exp2_packet_loss_summary.csv",
            "exp2_raw": "artifacts/experiments/exp2_packet_loss_raw.csv",
            "exp2_figure": "artifacts/figures/exp2_packet_loss_robustness.png",
            "exp3_summary": "artifacts/experiments/exp3_missing_and_alerts.csv",
            "exp3_alert_export": "artifacts/experiments/exp3_alert_log_export.csv",
        },
        "config_snapshot": snapshot_config(cfg),
    }
    manifest_path = Path(paths["experiments_dir"]) / "experiment_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return manifest_path


def run_all_experiments(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    progress: Progress = None,
) -> dict[str, Any]:
    """训练一次，然后串行运行三个实验并写入 manifest。"""

    df = load_dataset(cfg)
    split = split_dataset(df, cfg)
    trained, model_metrics, _ = train_from_config(cfg, paths)

    if progress:
        progress(0, 3, "实验一：分类效果")
    exp1 = run_experiment_1(cfg, paths, trained=trained, dataset=df)
    if progress:
        progress(1, 3, "实验二：丢包鲁棒性")
    exp2 = run_experiment_2(cfg, paths, trained=trained)
    if progress:
        progress(2, 3, "实验三：缺失值与告警")
    exp3 = run_experiment_3(cfg, paths, trained=trained)
    if progress:
        progress(3, 3, "全部实验完成")

    manifest_path = write_experiment_manifest(cfg, paths, split, model_metrics)
    return {
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
        "manifest_path": manifest_path,
        "model_metrics": model_metrics,
    }
