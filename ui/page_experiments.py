"""实验测试页：一次运行三个实验，并直接展示全部结果与解释。"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.experiments import run_all_experiments
from src.services import ModelService
from ui.common import (
    data_table,
    dataset_bundle,
    get_config,
    get_paths,
    page_header,
    read_experiment_csv,
    render_sidebar,
    section,
    topbar,
)

render_sidebar()

cfg = get_config()
bundle = dataset_bundle()
paths = get_paths()
status = ModelService(cfg, paths).status()

topbar(
    [
        f"数据 <b>{len(bundle['df']):,}</b> 条",
        f"划分 <b>{' / '.join(f'{v:,}' for v in bundle['sizes'].values())}</b>",
        f"项目种子 <b>{cfg['project']['seed']}</b>",
        f"网络种子 <b>{len(cfg['wsn']['seeds'])} 个</b>",
        f"丢包率 <b>{' / '.join(str(int(x * 100)) + '%' for x in cfg['wsn']['loss_rates'])}</b>",
    ],
    brand=False,
)

page_header(
    "实验测试",
    "固定随机种子实际运行；测试集只用于最终评估。",
    kicker="EXPERIMENTS & TESTS",
)

if not status["exists"]:
    st.warning("当前没有已保存模型。运行实验时会先自动训练模型，并用验证集校准告警阈值。")


def make_progress():
    bar = st.progress(0, text="准备…")

    def callback(done: int, total: int, text: str) -> None:
        bar.progress(min(max(done / max(total, 1), 0.0), 1.0), text=text)

    return bar, callback


exp1_done = (paths["experiments_dir"] / "exp1_classification_metrics.csv").exists()
exp2_done = (paths["experiments_dir"] / "exp2_packet_loss_summary.csv").exists()
exp3_done = (paths["experiments_dir"] / "exp3_missing_and_alerts.csv").exists()
all_done = exp1_done and exp2_done and exp3_done

run_all = st.button(
    "重新运行全部实验" if all_done else "运行全部实验",
    type="primary",
    use_container_width=True,
)
if run_all:
    bar, progress = make_progress()
    try:
        result = run_all_experiments(cfg, paths, progress=progress)
        st.success(f"全部实验完成，产物清单：{result['manifest_path']}")
        bar.progress(1.0, text="完成")
        st.rerun()
    except Exception as exc:
        bar.empty()
        st.exception(exc)
        st.stop()

st.caption(
    "以下为三个实验的实际运行结果。"
    if all_done
    else "尚未生成完整实验结果。"
)

# ---------------------------------------------------------------------------
# 实验一
# ---------------------------------------------------------------------------
section(
    "实验一 · 模型分类效果",
    "在测试集上区分 Safe / Aggressive / Distracted。"
    "Accuracy 与 Macro-F1 越接近 1 越好；各类 Recall 表示该类样本被找回的比例。",
)
summary1 = read_experiment_csv("exp1_classification_metrics.csv")
if summary1 is None:
    st.info("尚未生成实验一结果。")
else:
    shown = summary1.drop(columns=[c for c in ("confusion_matrix",) if c in summary1.columns])
    data_table(shown, float_fmt="{:.4f}")
    test_row = summary1[summary1["split"] == "test"]
    if not test_row.empty:
        row = test_row.iloc[0]
        cols = st.columns(5)
        cols[0].metric("Accuracy", f"{row['accuracy']:.4f}")
        cols[1].metric("Macro Precision", f"{row['precision_macro']:.4f}")
        cols[2].metric("Macro Recall", f"{row['recall_macro']:.4f}")
        cols[3].metric("Macro-F1", f"{row['f1_macro']:.4f}")
        cols[4].metric("测试样本", f"{int(row['n_samples']):,}")
        st.caption(
            f"测试集 {int(row['n_samples']):,} 条中 Macro-F1 = {row['f1_macro']:.4f}，"
            "说明三分类整体区分能力；若接近 1.0，需结合数据来源解释（模拟数据的类别可分性较强）。"
        )
        recall_cols = [c for c in summary1.columns if c.startswith("recall_")]
        section("各类别 Recall（测试集）")
        st.bar_chart(
            pd.DataFrame(
                {"Recall": [row[c] for c in recall_cols]},
                index=[c.replace("recall_", "") for c in recall_cols],
            ),
            height=190,
            horizontal=True,
            color="#22d3ee",
        )
        st.caption("某一类 Recall 偏低，说明该类别更容易被漏判；三类都高则说明没有明显偏向。")
    per_class = read_experiment_csv("exp1_test_per_class_metrics.csv")
    if per_class is not None:
        section("测试集各类别指标")
        data_table(per_class, float_fmt="{:.4f}")
    figure = paths["figures_dir"] / "exp1_confusion_matrix_test.png"
    if figure.exists():
        st.image(str(figure), width=560, caption="测试集混淆矩阵：对角线越深表示判对越多，非对角线表示混淆。")
    st.download_button(
        "下载实验一指标 CSV",
        data=summary1.to_csv(index=False).encode("utf-8-sig"),
        file_name="exp1_classification_metrics.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# 实验二
# ---------------------------------------------------------------------------
section(
    "实验二 · 网络丢包鲁棒性",
    "四节点单跳网络出现丢包、特征缺失后的模型表现。"
    "PDR 与完整样本率描述网络；Macro-F1 与各类 Recall 描述模型。",
)
summary2 = read_experiment_csv("exp2_packet_loss_summary.csv")
if summary2 is None:
    st.info("尚未生成实验二结果。")
else:
    display_columns = [
        c
        for c in [
            "loss_rate",
            "n_runs",
            "pdr_mean",
            "pdr_std",
            "avg_delay_ms_mean",
            "avg_delay_ms_std",
            "complete_sample_rate_mean",
            "macro_f1_mean",
            "macro_f1_std",
            "recall_Safe_mean",
            "recall_Aggressive_mean",
            "recall_Distracted_mean",
        ]
        if c in summary2.columns
    ]
    data_table(summary2[display_columns], float_fmt="{:.4f}")
    if {"loss_rate", "macro_f1_mean"} <= set(summary2.columns):
        low = summary2.sort_values("loss_rate").iloc[0]
        high = summary2.sort_values("loss_rate").iloc[-1]
        st.caption(
            f"丢包率从 {low['loss_rate']*100:.0f}% 升到 {high['loss_rate']*100:.0f}% 时，"
            f"完整样本率 {low['complete_sample_rate_mean']:.3f} → {high['complete_sample_rate_mean']:.3f}，"
            f"Macro-F1 {low['macro_f1_mean']:.3f} → {high['macro_f1_mean']:.3f}。"
            "下降幅度反映模型对缺失特征的敏感程度。"
        )
    summary2 = summary2.copy()
    summary2["loss_rate_pct"] = summary2["loss_rate"] * 100
    st.line_chart(
        summary2.set_index("loss_rate_pct")[["pdr_mean", "complete_sample_rate_mean", "macro_f1_mean"]],
        height=260,
    )
    st.caption("横轴为配置丢包率（%）；三条线分别对应网络投递率、完整样本率与模型 Macro-F1。")
    figure = paths["figures_dir"] / "exp2_packet_loss_robustness.png"
    if figure.exists():
        st.image(str(figure), use_container_width=True)
    raw = read_experiment_csv("exp2_packet_loss_raw.csv")
    if raw is not None:
        with st.expander("逐次原始结果（每个丢包率 × 每个随机种子）"):
            st.dataframe(raw, use_container_width=True, hide_index=True)
    thresholds = read_experiment_csv("exp2_alert_thresholds.csv")
    if thresholds is not None:
        with st.expander("本次实验使用的告警阈值（由验证集校准）"):
            data_table(thresholds, float_fmt="{:.4g}")
    st.download_button(
        "下载实验二汇总 CSV",
        data=summary2.to_csv(index=False).encode("utf-8-sig"),
        file_name="exp2_packet_loss_summary.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# 实验三
# ---------------------------------------------------------------------------
section(
    "实验三 · 缺失特征与三级告警",
    "丢包造成 NaN 后的推理、三级告警与日志导出。"
    "对比无丢包、20% 丢包、20% 丢包且 N4 节点故障三个场景。",
)
summary3 = read_experiment_csv("exp3_missing_and_alerts.csv")
if summary3 is None:
    st.info("尚未生成实验三结果。")
else:
    data_table(summary3, float_fmt="{:.4f}")
    st.caption(
        "incomplete_samples 是实际缺失样本数，prediction_success_rate 是模型仍能给出预测的比例；"
        "N4 故障时 phone_usage 与 reaction_time 全部缺失，Distracted 识别会明显退化。"
    )
    export = paths["experiments_dir"] / "exp3_alert_log_export.csv"
    if export.exists():
        alerts = pd.read_csv(export)
        section("告警日志导出预览", f"文件：{export.name}；共 {len(alerts):,} 条")
        st.dataframe(alerts.head(100), use_container_width=True, hide_index=True)
        st.download_button(
            "下载实验三告警日志导出 CSV",
            data=alerts.to_csv(index=False).encode("utf-8-sig"),
            file_name="exp3_alert_log_export.csv",
            mime="text/csv",
        )
    st.download_button(
        "下载实验三场景汇总 CSV",
        data=summary3.to_csv(index=False).encode("utf-8-sig"),
        file_name="exp3_missing_and_alerts.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# 清单
# ---------------------------------------------------------------------------
with st.expander("实验产物清单（配置、划分与文件路径）", expanded=False):
    manifest_path = paths["experiments_dir"] / "experiment_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        st.json(manifest.get("artifacts", {}))
        st.caption(f"生成时间：{manifest.get('generated_at')}　·　种子：{manifest.get('project_seed')}")
        st.download_button(
            "下载实验清单 JSON",
            data=json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="experiment_manifest.json",
            mime="application/json",
        )
    else:
        st.info("运行全部实验后会生成 experiment_manifest.json。")
