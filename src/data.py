"""数据读取、校验、数据质量检查与训练/验证/测试划分。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import all_features, label_order, load_config, resolve_path


class DataValidationError(ValueError):
    """CSV 字段、标签或数值内容不符合项目要求。"""


@dataclass
class DataSplitResult:
    """划分结果（领域模型层）：训练/验证/测试集与固定随机种子。"""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    seed: int

    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "test": len(self.test),
        }

    def ids(self) -> dict[str, list[int]]:
        return {
            "train": self.train["sample_id"].astype(int).tolist(),
            "validation": self.validation["sample_id"].astype(int).tolist(),
            "test": self.test["sample_id"].astype(int).tolist(),
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(k): _jsonable(v) for k, v in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"数据文件不存在：{path}\n"
            "请从 Kaggle 下载数据集并把 Driver_Behavior.csv 放到 data/ 目录，"
            "或运行 python scripts/download_data.py。"
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - pandas 的具体异常类型较多
        raise DataValidationError(f"CSV 读取失败：{path}；原因：{exc}") from exc
    if df.empty:
        raise DataValidationError("CSV 为空，无法进行训练或分析。")
    df.columns = [str(column).strip() for column in df.columns]
    return df


def validate_dataset(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """检查必需字段、标签和数值类型，返回规范化后的副本。"""

    features = all_features(cfg)
    target = cfg["data"]["target"]
    labels = label_order(cfg)

    missing_columns = [column for column in features + [target] if column not in df.columns]
    if missing_columns:
        raise DataValidationError(
            "CSV 缺少必需字段："
            + "、".join(missing_columns)
            + f"\n实际字段：{list(df.columns)}"
        )

    clean = df.copy()
    for column in features:
        coerced = pd.to_numeric(clean[column], errors="coerce")
        invalid = int(coerced.isna().sum() - clean[column].isna().sum())
        if invalid > 0:
            raise DataValidationError(
                f"特征 {column} 有 {invalid} 个非数值内容，无法作为数值特征使用。"
            )
        clean[column] = coerced.astype("float64")

    clean[target] = clean[target].astype("string").str.strip()
    if clean[target].isna().any():
        raise DataValidationError(f"目标字段 {target} 存在空标签。")
    unknown = sorted(set(clean[target].unique()) - set(labels))
    if unknown:
        raise DataValidationError(
            f"目标字段 {target} 出现未知标签 {unknown}；"
            f"本项目要求标签为 {labels}。"
        )

    if len(clean) < 30:
        raise DataValidationError(f"样本量过小（{len(clean)} 行），不足以划分训练/验证/测试集。")

    clean = clean.reset_index(drop=True)
    if "sample_id" not in clean.columns:
        clean.insert(0, "sample_id", np.arange(len(clean), dtype=int))
    else:
        clean["sample_id"] = pd.to_numeric(clean["sample_id"], errors="coerce")
        if clean["sample_id"].isna().any() or clean["sample_id"].duplicated().any():
            raise DataValidationError("输入中的 sample_id 必须唯一且为数值。")
        clean["sample_id"] = clean["sample_id"].astype(int)
    return clean


def load_dataset(cfg: dict[str, Any] | None = None, path: str | Path | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    csv_path = Path(path) if path is not None else resolve_path(cfg, "data.csv_path")
    return validate_dataset(read_csv(csv_path), cfg)


def outlier_summary(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        series = pd.to_numeric(df[feature], errors="coerce").dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile([0.25, 0.75]).tolist()
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (series < low) | (series > high)
        rows.append(
            {
                "feature": feature,
                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(iqr),
                "lower_bound": float(low),
                "upper_bound": float(high),
                "outlier_count": int(mask.sum()),
                "outlier_pct": float(mask.mean() * 100),
                "min": float(series.min()),
                "max": float(series.max()),
            }
        )
    return pd.DataFrame(rows)


def dataset_report(df: pd.DataFrame, cfg: dict[str, Any], source: str = "") -> dict[str, Any]:
    """生成 JSON 可序列化的数据质量报告。"""

    features = all_features(cfg)
    target = cfg["data"]["target"]
    labels = label_order(cfg)
    missing = df.isna().sum()
    class_counts = {label: int((df[target] == label).sum()) for label in labels}
    total = int(len(df))
    class_pct = {label: round(count / total * 100, 3) for label, count in class_counts.items()}

    numeric = df[features]
    describe = {
        column: {str(k): _jsonable(v) for k, v in values.items()}
        for column, values in numeric.describe().to_dict().items()
    }
    dtypes = {column: str(dtype) for column, dtype in df.dtypes.items()}
    outliers = outlier_summary(df, features)
    constant = [column for column in features if numeric[column].nunique(dropna=True) <= 1]

    return {
        "source": source,
        "n_rows": total,
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": dtypes,
        "missing_total": int(missing.sum()),
        "missing": {str(k): int(v) for k, v in missing.items()},
        "missing_pct": {str(k): round(float(v) / total * 100, 4) for k, v in missing.items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": class_counts,
        "class_pct": class_pct,
        "class_imbalance_ratio": round(
            max(class_counts.values()) / max(min(class_counts.values()), 1), 4
        ),
        "describe": describe,
        "outliers": _records(outliers),
        "outlier_total": int(outliers["outlier_count"].sum()) if not outliers.empty else 0,
        "constant_features": constant,
        "feature_ranges": {
            column: {
                "min": float(numeric[column].min()),
                "max": float(numeric[column].max()),
                "mean": float(numeric[column].mean()),
            }
            for column in features
        },
    }


def save_report(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def split_dataset(df: pd.DataFrame, cfg: dict[str, Any]) -> DataSplitResult:
    """分层划分 70% / 15% / 15%，随机种子固定。

    先切出测试集，再从剩余数据切验证集，保证三者互不重叠。
    """

    target = cfg["data"]["target"]
    seed = int(cfg["project"]["seed"])
    test_size = float(cfg["split"]["test_size"])
    val_size = float(cfg["split"]["val_size"])
    if not 0 < test_size < 1 or not 0 < val_size < 1:
        raise ValueError("split.test_size 与 split.val_size 必须位于 (0, 1) 区间")
    if test_size + val_size >= 1:
        raise ValueError("test_size + val_size 必须小于 1")

    stratify = df[target] if cfg["split"].get("stratify", True) else None
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=stratify
    )
    relative_val = val_size / (1.0 - test_size)
    stratify_train_val = train_val[target] if stratify is not None else None
    train, validation = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=seed,
        stratify=stratify_train_val,
    )

    train = train.sort_values("sample_id").reset_index(drop=True)
    validation = validation.sort_values("sample_id").reset_index(drop=True)
    test = test.sort_values("sample_id").reset_index(drop=True)

    # 防御性检查：绝不允许样本跨集合重复
    sets = [set(train["sample_id"]), set(validation["sample_id"]), set(test["sample_id"])]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("数据划分出现重叠样本，已中止以避免数据泄漏。")

    return DataSplitResult(train=train, validation=validation, test=test, seed=seed)


# 兼容旧调用方；类图与领域层统一使用 DataSplitResult。
SplitResult = DataSplitResult


def feature_frame(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """只取模型特征列，并统一为数值类型（保留 NaN 供 LightGBM 原生处理）。"""

    return df[all_features(cfg)].apply(pd.to_numeric, errors="coerce").astype("float64")


def target_series(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    return df[cfg["data"]["target"]].astype(str)
