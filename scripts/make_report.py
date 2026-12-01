"""根据实际实验产物生成 Markdown 实验报告。

不会编造未运行的结果：缺失的产物会在报告中明确写为“未运行 / 未生成”。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_paths, load_config  # noqa: E402


def md_table(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    if frame is None or frame.empty:
        return "_（无数据）_"
    columns = list(frame.columns)
    lines = ["| " + " | ".join(str(c) for c in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append("" if pd.isna(value) else floatfmt.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    cfg = load_config()
    paths = get_paths(cfg)
    reports_dir = paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload = read_json(paths["metrics_dir"] / "model_metrics.json")
    thresholds = read_json(paths["model_dir"] / "alert_thresholds.json")
    meta = read_json(paths["model_dir"] / "model_meta.json")
    exp1 = read_csv(paths["experiments_dir"] / "exp1_classification_metrics.csv")
    exp2 = read_csv(paths["experiments_dir"] / "exp2_packet_loss_summary.csv")
    exp3 = read_csv(paths["experiments_dir"] / "exp3_missing_and_alerts.csv")
    manifest = read_json(paths["experiments_dir"] / "experiment_manifest.json")

    lines: list[str] = []
    lines.append("# 基于模拟车辆遥测数据的驾驶行为监测与分级告警系统 · 实验报告\n")
    lines.append("> 本报告由 `scripts/make_report.py` 读取 `artifacts/` 中的实际产物自动生成。")
    lines.append("> 未运行的实验会明确标注为“未运行”，不会填充任何虚构数字。")
    lines.append("> 无线传感网络部分是**基于表格数据的 Python 逻辑仿真**，不是真实无线硬件或协议测试；")
    lines.append("> 风险评分 `R = P(Aggressive) + P(Distracted)` 仅是模型预测倾向，**不是事故概率**。\n")

    lines.append("## 1. 数据与运行配置\n")
    if meta:
        summary = meta.get("data_summary", {})
        lines.append(f"- 数据集：`{summary.get('dataset_path', '未知')}`")
        lines.append(f"- 样本数：{summary.get('n_rows', '未知')}")
        lines.append(f"- 数据划分：{summary.get('split_sizes', '未知')}")
        lines.append(f"- 划分随机种子：{summary.get('split_seed', cfg['project']['seed'])}")
        lines.append(f"- 模型版本：{meta.get('model_version')}，训练时间：{meta.get('trained_at')}")
        lines.append(f"- LightGBM 参数：`{json.dumps(meta.get('params', {}), ensure_ascii=False)}`")
    else:
        lines.append("- 模型元数据未生成（尚未训练）。")
    lines.append(f"- 项目配置：`config/config.yaml`，项目随机种子 {cfg['project']['seed']}。")
    if thresholds:
        lines.append(f"- 告警阈值来源：{thresholds.get('source')}，"
                     f"校准时间 {thresholds.get('calibrated_at')}。")
        threshold_rows = []
        calibration = thresholds.get("calibration", {})
        for level in (1, 2, 3):
            key = f"level{level}"
            item = calibration.get(key, {})
            threshold_rows.append({
                "等级": {1: "一级提醒", 2: "二级预警", 3: "三级告警"}[level],
                "风险阈值": thresholds.get(key),
                "目标精确率": item.get("target_precision"),
                "验证集精确率": item.get("final_validation_precision"),
                "验证集召回率": item.get("final_validation_recall"),
                "验证集告警率": item.get("final_validation_alert_rate"),
            })
        lines.append("")
        lines.append(md_table(pd.DataFrame(threshold_rows)))
        lines.append("")
        lines.append("> 风险阈值 R = P(Aggressive) + P(Distracted)，在验证集上校准，"
                     "测试集不参与阈值选择。若校准阈值低于配置的可解释下限，"
                     "则采用后备下限（只会提高精确率）。本数据上模型概率高度饱和，"
                     "三个等级会落在同一操作点，因此一级/二级告警很少触发，"
                     "这是实际输出分布，不是预设等级。\n")
    else:
        lines.append("- 告警阈值尚未校准。\n")

    lines.append("## 2. 实验一：模型分类效果\n")
    if metrics_payload:
        for split_name in ("validation", "test"):
            split_metrics = metrics_payload.get(split_name)
            if not split_metrics:
                continue
            lines.append(f"### {split_name} 集\n")
            rows = []
            for label in split_metrics.get("labels", []):
                item = split_metrics["per_class"][label]
                rows.append({
                    "类别": label,
                    "Precision": item["precision"],
                    "Recall": item["recall"],
                    "F1": item["f1"],
                    "Support": item["support"],
                })
            rows.append({
                "类别": "Macro 平均",
                "Precision": split_metrics["precision_macro"],
                "Recall": split_metrics["recall_macro"],
                "F1": split_metrics["f1_macro"],
                "Support": split_metrics["n_samples"],
            })
            rows.append({
                "类别": "Accuracy",
                "Precision": None,
                "Recall": None,
                "F1": split_metrics["accuracy"],
                "Support": split_metrics["n_samples"],
            })
            lines.append(md_table(pd.DataFrame(rows)))
            lines.append("")
            matrix = pd.DataFrame(
                split_metrics["confusion_matrix"],
                index=[f"真实 {x}" for x in split_metrics["labels"]],
                columns=[f"预测 {x}" for x in split_metrics["labels"]],
            ).rename_axis("真实 \\ 预测").reset_index()
            lines.append("混淆矩阵：\n")
            lines.append(md_table(matrix, floatfmt="{:.0f}"))
            lines.append("")
        lines.append("图表：`artifacts/figures/exp1_confusion_matrix_test.png`、"
                     "`artifacts/figures/exp1_feature_importance.png`。\n")
    elif exp1 is not None:
        lines.append(md_table(exp1))
        lines.append("")
    else:
        lines.append("实验一尚未运行：缺少 `artifacts/metrics/model_metrics.json` 与 "
                     "`artifacts/experiments/exp1_classification_metrics.csv`。\n")

    lines.append("## 3. 实验二：丢包鲁棒性\n")
    if exp2 is not None:
        columns = [c for c in [
            "loss_rate", "n_runs", "pdr_mean", "avg_delay_ms_mean",
            "complete_sample_rate_mean", "macro_f1_mean",
            "recall_Safe_mean", "recall_Aggressive_mean", "recall_Distracted_mean",
        ] if c in exp2.columns]
        lines.append(md_table(exp2[columns]))
        lines.append("")
        lines.append("图表：`artifacts/figures/exp2_packet_loss_robustness.png`。")
        lines.append("说明：丢包后特征保留为缺失值（NaN），由 LightGBM 原生缺失处理直接预测，"
                     "未使用原始数据回填。\n")
    else:
        lines.append("实验二尚未运行：缺少 `artifacts/experiments/exp2_packet_loss_summary.csv`。\n")

    lines.append("## 4. 实验三：缺失值与告警测试\n")
    if exp3 is not None:
        lines.append(md_table(exp3))
        lines.append("")
        if (paths["experiments_dir"] / "exp3_alert_log_export.csv").exists():
            alert_export = pd.read_csv(paths["experiments_dir"] / "exp3_alert_log_export.csv")
            level_counts = (
                alert_export["alert_label"].value_counts().rename_axis("告警等级").reset_index(name="数量")
                if "alert_label" in alert_export.columns else None
            )
            lines.append(f"告警日志导出共 {len(alert_export)} 条，文件 "
                         "`artifacts/experiments/exp3_alert_log_export.csv`。\n")
            if level_counts is not None:
                lines.append(md_table(level_counts, floatfmt="{:.0f}"))
                lines.append("")
    else:
        lines.append("实验三尚未运行：缺少 `artifacts/experiments/exp3_missing_and_alerts.csv`。\n")

    lines.append("## 5. 复现方式\n")
    lines.append("```bash")
    lines.append("pip install -r requirements.txt")
    lines.append("python scripts/train_model.py")
    lines.append("python scripts/run_experiments.py --only all")
    lines.append("python scripts/make_report.py")
    lines.append("streamlit run app.py")
    lines.append("```\n")
    if manifest:
        lines.append(f"实验清单：`artifacts/experiments/experiment_manifest.json`，"
                     f"生成时间 {manifest.get('generated_at')}，种子 {manifest.get('project_seed')}。\n")

    output = reports_dir / "experiment_report.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告已生成：{output}")


if __name__ == "__main__":
    main()
