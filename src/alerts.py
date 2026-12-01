"""风险评分、验证集阈值校准、三级告警与告警日志。

风险评分定义为 R = P(Aggressive) + P(Distracted)。它只表示模型对风险行为
类别的预测倾向，不是事故概率，也不是对真实驾驶安全的官方评级。
"""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import all_features, label_order

THRESHOLDS_FILENAME = "alert_thresholds.json"
LEVEL_LABELS = {0: "正常", 1: "一级提醒", 2: "二级预警", 3: "三级告警"}
LEVEL_COLORS = {0: "#2E8B57", 1: "#E6A23C", 2: "#D9534F", 3: "#8B0000"}
_OPERATORS = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}


@dataclass
class AlertRule:
    """一条可配置的阈值规则（领域模型层）。

    所有规则阈值都是本项目的仿真配置，不是正式道路安全标准。
    """

    id: str
    field: str
    operator: str
    threshold: float
    severity: int
    label: str
    message: str

    @property
    def value(self) -> float:
        """兼容旧字段名；类图字段名为“阈值 threshold”。"""

        return self.threshold

    @property
    def description(self) -> str:
        return self.message

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "AlertRule":
        op = str(raw["operator"])
        if op not in _OPERATORS:
            raise ValueError(f"告警规则 {raw.get('id')} 使用了不支持的运算符：{op}")
        if int(raw["severity"]) not in (1, 2, 3):
            raise ValueError(f"告警规则 {raw.get('id')} 的 severity 必须为 1/2/3")
        return cls(
            id=str(raw["id"]),
            field=str(raw["field"]),
            operator=op,
            threshold=float(raw["value"]),
            severity=int(raw["severity"]),
            label=str(raw.get("label", raw["id"])),
            message=str(raw.get("message", "{value} {operator} {threshold}")),
        )

    def triggered(self, value: float) -> bool:
        return bool(_OPERATORS[self.operator](float(value), self.threshold))

    def describe(self, value: float) -> str:
        return self.message.format(
            value=float(value), threshold=self.threshold, operator=self.operator
        )


# 兼容旧调用方；类图与领域层统一使用 AlertRule。
Rule = AlertRule


@dataclass
class AssessmentResult:
    """一次样本评估的领域结果，包含模型等级与规则等级合并后的最终等级。"""

    risk_score: float
    model_level: int
    rule_level: int
    level: int
    level_label: str
    reasons: list[str] = field(default_factory=list)
    triggered_rules: list[str] = field(default_factory=list)
    unavailable_rules: list[str] = field(default_factory=list)
    missing_features: list[str] = field(default_factory=list)
    feature_completeness: float = 1.0

    @property
    def completeness(self) -> float:
        """类图字段名：特征完整度（与 feature_completeness 同义）。"""

        return float(self.feature_completeness)


# 兼容旧调用方；类图与领域层统一使用 AssessmentResult。
Assessment = AssessmentResult


def load_rules(cfg: dict[str, Any]) -> list[AlertRule]:
    return [AlertRule.from_config(raw) for raw in cfg["alerts"].get("rules", [])]


def _risk(probabilities: dict[str, float]) -> float:
    return float(probabilities.get("Aggressive", 0.0) + probabilities.get("Distracted", 0.0))


def _level_from_score(score: float, thresholds: dict[str, float]) -> int:
    if score >= float(thresholds["level3"]):
        return 3
    if score >= float(thresholds["level2"]):
        return 2
    if score >= float(thresholds["level1"]):
        return 1
    return 0


def _precision_recall_at(
    scores: np.ndarray, risky: np.ndarray, threshold: float
) -> tuple[float, float, int]:
    predicted = scores >= threshold
    positives = int(predicted.sum())
    if positives == 0:
        return 0.0, 0.0, 0
    true_positive = int((predicted & risky).sum())
    precision = true_positive / positives
    recall = true_positive / max(int(risky.sum()), 1)
    return float(precision), float(recall), positives


def calibrate_thresholds(
    validation_prediction: pd.DataFrame,
    y_true: Iterable[str],
    cfg: dict[str, Any],
    min_alert_support: int = 10,
) -> dict[str, Any]:
    """在验证集上按目标精确率校准三级风险阈值。

    对每个等级，从低到高扫描候选阈值，选择第一个满足
    ``precision >= target`` 且告警样本数不少于 ``min_alert_support`` 的阈值，
    从而在满足精确率的前提下尽量提高召回率。测试集不参与校准。
    """

    y_true = np.asarray(list(y_true)).astype(str)
    if len(y_true) != len(validation_prediction):
        raise ValueError("验证集标签与预测结果长度不一致")
    risky = y_true != "Safe"
    scores = (
        validation_prediction["p_Aggressive"].to_numpy(dtype=float)
        + validation_prediction["p_Distracted"].to_numpy(dtype=float)
    )
    if not risky.any():
        raise ValueError("验证集没有风险类样本，无法校准阈值")

    target_precision = cfg["alerts"]["target_precision"]
    candidates = np.unique(np.concatenate([scores, np.array([0.0, 1.0])]))
    calibrations: dict[str, Any] = {}
    thresholds: dict[str, float] = {}

    for level, key in ((3, "level3"), (2, "level2"), (1, "level1")):
        target = float(target_precision[key])
        chosen = None
        best_fallback = None
        for threshold in candidates:
            precision, recall, positives = _precision_recall_at(scores, risky, float(threshold))
            if positives < min_alert_support:
                continue
            if best_fallback is None or precision > best_fallback[1]:
                best_fallback = (float(threshold), precision, recall, positives)
            if precision >= target:
                chosen = (float(threshold), precision, recall, positives)
                break
        if chosen is None:
            chosen = best_fallback or (1.0, 0.0, 0.0, 0)
        thresholds[key] = chosen[0]
        calibrations[key] = {
            "target_precision": target,
            "threshold": chosen[0],
            "validation_precision": chosen[1],
            "validation_recall": chosen[2],
            "validation_alert_count": chosen[3],
            "validation_alert_rate": chosen[3] / len(y_true),
        }

    # 保证阈值单调：一级 <= 二级 <= 三级
    thresholds["level1"] = min(thresholds["level1"], thresholds["level2"])
    thresholds["level2"] = min(thresholds["level2"], thresholds["level3"])

    # 概率饱和（例如本数据中 LightGBM 输出接近 0/1）时，校准会得到极小的
    # 阈值，虽然数学上满足精确率目标，却不利于展示和人工理解。这里用配置中
    # 的后备阈值作为“最小可解释阈值”下限；抬高阈值只会提高精确率、降低召回，
    # 不会破坏“精确率 >= 目标”的校准约束。
    floor = cfg["alerts"].get("fallback_thresholds", {})
    for key in ("level1", "level2", "level3"):
        floor_value = float(floor.get(key, 0.0))
        if floor_value > thresholds[key]:
            calibrations[key]["threshold_floor_applied"] = floor_value
            calibrations[key]["threshold_before_floor"] = thresholds[key]
            thresholds[key] = floor_value
    thresholds["level1"] = min(thresholds["level1"], thresholds["level2"])
    thresholds["level2"] = min(thresholds["level2"], thresholds["level3"])

    # 用最终阈值重新计算报告（前面的扫描可能因单调修正而变化）
    for key in ("level1", "level2", "level3"):
        precision, recall, positives = _precision_recall_at(
            scores, risky, thresholds[key]
        )
        calibrations[key].update(
            {
                "threshold": thresholds[key],
                "final_validation_precision": precision,
                "final_validation_recall": recall,
                "final_validation_alert_count": positives,
                "final_validation_alert_rate": positives / len(y_true),
            }
        )

    return {
        "level1": thresholds["level1"],
        "level2": thresholds["level2"],
        "level3": thresholds["level3"],
        "calibrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "calibration_split": "validation",
        "n_validation_samples": int(len(y_true)),
        "n_risky_validation_samples": int(risky.sum()),
        "risk_definition": "R = P(Aggressive) + P(Distracted)",
        "disclaimer": "风险评分表示模型对风险行为类别的预测倾向，不代表事故概率。",
        "calibration": calibrations,
        "source": "validation_calibration",
    }


def calibrate_and_save(
    trained_model: Any,
    validation: pd.DataFrame,
    cfg: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, Any]:
    from .model import predict_proba_frame

    prediction = predict_proba_frame(trained_model, validation)
    thresholds = calibrate_thresholds(
        prediction, validation[cfg["data"]["target"]].astype(str).tolist(), cfg
    )
    save_thresholds(thresholds, paths)
    return thresholds


def save_thresholds(thresholds: dict[str, Any], paths: dict[str, Path]) -> Path:
    path = Path(paths["model_dir"]) / THRESHOLDS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_thresholds(cfg: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    path = Path(paths["model_dir"]) / THRESHOLDS_FILENAME
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if all(key in data for key in ("level1", "level2", "level3")):
                data["source"] = data.get("source", "validation_calibration")
                return data
        except json.JSONDecodeError:
            pass
    fallback = cfg["alerts"].get("fallback_thresholds", {})
    return {
        "level1": float(fallback.get("level1", 0.4)),
        "level2": float(fallback.get("level2", 0.6)),
        "level3": float(fallback.get("level3", 0.8)),
        "calibrated_at": None,
        "calibration": {},
        "source": "fallback_not_calibrated",
        "disclaimer": "尚未使用验证集校准，当前为配置中的后备阈值。",
    }


def assess_record(
    row: pd.Series,
    probabilities: dict[str, float],
    thresholds: dict[str, float],
    cfg: dict[str, Any],
    rules: list[AlertRule] | None = None,
) -> AssessmentResult:
    risk = _risk(probabilities)
    model_level = _level_from_score(risk, thresholds)
    reasons: list[str] = []
    if model_level > 0:
        reasons.append(
            f"模型风险评分 R={risk:.3f} 达到{LEVEL_LABELS[model_level]}阈值 "
            f"{thresholds[f'level{model_level}']:.4g}"
        )

    rule_level = 0
    triggered: list[str] = []
    unavailable: list[str] = []
    for rule in (rules if rules is not None else load_rules(cfg)):
        value = row.get(rule.field, np.nan)
        if pd.isna(value):
            unavailable.append(rule.id)
            continue
        if rule.triggered(float(value)):
            triggered.append(rule.id)
            rule_level = max(rule_level, rule.severity)
            reasons.append(f"[{rule.label}] " + rule.describe(float(value)))

    level = max(model_level, rule_level)
    if level > model_level and rule_level > 0:
        reasons.append(
            f"阈值规则将告警等级提升至 {LEVEL_LABELS[level]}（规则最高等级 {rule_level}）"
        )
    if level == 0:
        reasons = ["未触发风险阈值或规则"]

    missing = [feature for feature in all_features(cfg) if pd.isna(row.get(feature, np.nan))]
    completeness = 1.0 - len(missing) / len(all_features(cfg))
    return AssessmentResult(
        risk_score=risk,
        model_level=model_level,
        rule_level=rule_level,
        level=level,
        level_label=LEVEL_LABELS[level],
        reasons=reasons,
        triggered_rules=triggered,
        unavailable_rules=unavailable,
        missing_features=missing,
        feature_completeness=completeness,
    )


def assess_dataframe(
    df: pd.DataFrame,
    prediction: pd.DataFrame,
    thresholds: dict[str, Any],
    cfg: dict[str, Any],
    source: str = "dataset",
    loss_rate: float | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """批量评估，返回告警记录表。"""

    if len(df) != len(prediction):
        raise ValueError("样本数与预测结果长度不一致")
    if "sample_id" in df.columns and "sample_id" in prediction.columns:
        if not np.array_equal(df["sample_id"].to_numpy(), prediction["sample_id"].to_numpy()):
            raise ValueError("样本 ID 与预测结果未对齐")
    features = all_features(cfg)
    target = cfg["data"]["target"]
    evaluated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rules = load_rules(cfg)
    n_features = len(features)

    records: list[dict[str, Any]] = []
    for position in range(len(df)):
        row = df.iloc[position]
        pred_row = prediction.iloc[position]
        probabilities = {
            label: float(pred_row.get(f"p_{label}", 0.0))
            for label in label_order(cfg)
        }
        assessment = assess_record(row, probabilities, thresholds, cfg, rules=rules)
        records.append(
            {
                "sample_id": int(row["sample_id"]) if "sample_id" in df.columns else position,
                "true_label": str(row[target]) if target in df.columns else "",
                "predicted_label": str(pred_row["predicted_label"]),
                "p_Safe": probabilities.get("Safe", 0.0),
                "p_Aggressive": probabilities.get("Aggressive", 0.0),
                "p_Distracted": probabilities.get("Distracted", 0.0),
                "risk_score": assessment.risk_score,
                "model_level": assessment.model_level,
                "rule_level": assessment.rule_level,
                "alert_level": assessment.level,
                "alert_label": assessment.level_label,
                "reasons": "；".join(assessment.reasons),
                "triggered_rules": ", ".join(assessment.triggered_rules),
                "missing_features": ", ".join(assessment.missing_features),
                "missing_count": len(assessment.missing_features),
                "feature_completeness": assessment.feature_completeness,
                "data_complete": len(assessment.missing_features) == 0,
                "source": source,
                "loss_rate": loss_rate if loss_rate is not None else np.nan,
                "seed": seed if seed is not None else np.nan,
                "evaluated_at": evaluated_at,
            }
        )
    return pd.DataFrame(records)


class AlertLog:
    """CSV 告警日志的追加、读取、筛选与导出。"""

    COLUMNS = [
        "sample_id",
        "true_label",
        "predicted_label",
        "p_Safe",
        "p_Aggressive",
        "p_Distracted",
        "risk_score",
        "model_level",
        "rule_level",
        "alert_level",
        "alert_label",
        "reasons",
        "triggered_rules",
        "missing_features",
        "missing_count",
        "feature_completeness",
        "data_complete",
        "source",
        "loss_rate",
        "seed",
        "evaluated_at",
        "logged_at",
    ]

    def __init__(self, path: str | Path):
        self.path = Path(path)

    @property
    def records(self) -> list[dict[str, Any]]:
        """当前日志中的记录（只读视图，便于类图对应“记录”属性）。"""

        return self.load().to_dict(orient="records")

    def append(self, alerts: pd.DataFrame) -> Path:
        if alerts.empty:
            return self.path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        frame = alerts.copy()
        frame["logged_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for column in self.COLUMNS:
            if column not in frame.columns:
                frame[column] = np.nan
        frame = frame[self.COLUMNS]
        header = not self.path.exists()
        frame.to_csv(self.path, mode="a", index=False, header=header, encoding="utf-8")
        return self.path

    def add_record(self, alerts: pd.DataFrame) -> Path:
        """类图方法别名：添加记录。"""

        return self.append(alerts)

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=self.COLUMNS)
        try:
            return pd.read_csv(self.path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=self.COLUMNS)

    def read(self) -> pd.DataFrame:
        """类图方法别名：读取日志。"""

        return self.load()

    def filter(
        self,
        min_level: int = 0,
        predicted_labels: Iterable[str] | None = None,
        only_incomplete: bool = False,
    ) -> pd.DataFrame:
        frame = self.load()
        if frame.empty:
            return frame
        frame = frame[pd.to_numeric(frame["alert_level"], errors="coerce").fillna(0) >= min_level]
        if predicted_labels:
            frame = frame[frame["predicted_label"].isin(list(predicted_labels))]
        if only_incomplete:
            frame = frame[frame["data_complete"].astype(str).str.lower() != "true"]
        return frame.reset_index(drop=True)

    def export(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.load().to_csv(path, index=False, encoding="utf-8-sig")
        return path


def thresholds_table(thresholds: dict[str, Any]) -> pd.DataFrame:
    rows = []
    calibration = thresholds.get("calibration") or {}
    for level, key in ((1, "level1"), (2, "level2"), (3, "level3")):
        row = calibration.get(key, {})
        rows.append(
            {
                "等级": LEVEL_LABELS[level],
                "风险阈值": thresholds[key],
                "目标精确率": row.get("target_precision", np.nan),
                "验证集精确率": row.get(
                    "final_validation_precision", row.get("validation_precision", np.nan)
                ),
                "验证集召回率": row.get(
                    "final_validation_recall", row.get("validation_recall", np.nan)
                ),
                "验证集告警率": row.get(
                    "final_validation_alert_rate", row.get("validation_alert_rate", np.nan)
                ),
            }
        )
    return pd.DataFrame(rows)
