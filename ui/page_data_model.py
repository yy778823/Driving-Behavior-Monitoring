"""数据与模型：数据检查 / 训练 LightGBM / 评估 / 阈值，一个页面两个 tab。"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import resolve_path
from src.model import MODEL_FILENAME
from src.plotting import save_feature_distributions
from src.services import AlertService, ModelService
from ui.common import (
    apply_css,
    chip,
    data_source_chip,
    data_table,
    dataset_bundle,
    get_config,
    get_model,
    get_paths,
    get_thresholds,
    html_chip,
    kpi,
    model_metrics_payload,
    page_header,
    render_sidebar,
    render_upload_area,
    section,
    topbar,
)

apply_css()
render_sidebar()

cfg = get_config()
paths = get_paths()
target = cfg["data"]["target"]
features = cfg["data"]["features"]

bundle = dataset_bundle(required=False)
if bundle is None:
    render_upload_area()
    st.stop()

df = bundle["df"]
report = bundle["report"]
model_service = ModelService(cfg, paths)
alert_service = AlertService(cfg, paths)
status = model_service.status()
thresholds = get_thresholds()
metrics_payload = model_metrics_payload()

model_meta = status.get("meta") or {}
f1_text = "—"
if metrics_payload and metrics_payload.get("test"):
    f1_text = f"{metrics_payload['test']['f1_macro']:.3f}"

topbar(
    [
        f"数据 <b>{len(df):,}</b> 行 · {df[target].nunique()} 类",
        f"模型 <b>{html_chip('v' + str(model_meta.get('version', '1')), 'doing') if status['exists'] else html_chip('未训练', 'todo')}</b>",
        f"Macro-F1 <b>{f1_text}</b>",
        f"阈值 <b>{thresholds['level1']:.2f} / {thresholds['level2']:.2f} / {thresholds['level3']:.2f}</b>",
        f'<span class="live"><span class="dot"></span>{html_chip("演示数据" if not st.session_state.get("active_data_path") else "用户数据", "todo")}</span>',
    ],
    brand=False,
)

page_header(
    "数据与模型",
    "先确认 CSV 的真实字段、标签与数据质量，再用 LightGBM 训练三分类模型；"
    "测试集只在最终评估时使用。",
    kicker="DATA & MODEL",
)

with st.expander("上传自己的 CSV（可选）", expanded=False):
    render_upload_area()

tab_data, tab_model = st.tabs(["数据", "训练与评估"])

# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
with tab_data:
    data_source_chip()
    top = st.columns(4)
    top[0].metric("样本数", f"{len(df):,}")
    top[1].metric("字段数", f"{df.shape[1]}")
    top[2].metric("缺失单元格", f"{report['missing_total']:,}")
    top[3].metric("完全重复行", f"{report['duplicate_rows']:,}")
    st.caption(
        f"数据源：`{report['source']}`　·　目标字段：`{target}`　·　特征数：{len(features)}"
    )

    sub_preview, sub_quality, sub_stats, sub_plots = st.tabs(
        ["数据预览", "质量检查", "描述统计", "分布图"]
    )

    with sub_preview:
        section("前 50 行", "列名、顺序与内容均来自当前 CSV。")
        st.dataframe(df.head(50), use_container_width=True, height=380)
        section("字段类型")
        schema = pd.DataFrame(
            {
                "字段": df.columns,
                "dtype": [str(dtype) for dtype in df.dtypes],
                "非空数": [int(df[column].notna().sum()) for column in df.columns],
                "唯一值": [int(df[column].nunique(dropna=True)) for column in df.columns],
            }
        )
        data_table(schema)
        st.download_button(
            "下载当前数据预览 CSV",
            data=df.head(1000).to_csv(index=False).encode("utf-8-sig"),
            file_name="dataset_preview.csv",
            mime="text/csv",
        )

    with sub_quality:
        section("缺失值")
        missing = pd.DataFrame(
            {
                "字段": list(report["missing"].keys()),
                "缺失数": list(report["missing"].values()),
                "缺失比例(%)": list(report["missing_pct"].values()),
            }
        )
        missing = missing[missing["缺失数"] > 0]
        if missing.empty:
            st.success("当前 CSV 没有缺失值。")
        else:
            data_table(missing)

        section("重复值与异常值")
        col1, col2, col3 = st.columns(3)
        col1.metric("完全重复行", report["duplicate_rows"])
        col2.metric("IQR 异常值总数", report["outlier_total"])
        col3.metric("常量特征数", len(report["constant_features"]))
        if report["duplicate_rows"]:
            st.warning("检测到完全重复行。项目默认保留原始数据，不擅自删除；如需去重请在数据准备阶段明确处理。")
        if report["constant_features"]:
            st.warning(f"常量特征（对模型无信息量）：{report['constant_features']}")
        outlier_frame = pd.DataFrame(report["outliers"])
        if not outlier_frame.empty:
            data_table(
                outlier_frame[
                    ["feature", "lower_bound", "upper_bound", "outlier_count", "outlier_pct", "min", "max"]
                ].rename(
                    columns={
                        "feature": "特征",
                        "lower_bound": "下界",
                        "upper_bound": "上界",
                        "outlier_count": "异常值数",
                        "outlier_pct": "异常值比例(%)",
                        "min": "最小值",
                        "max": "最大值",
                    }
                )
            )
            st.caption("异常值使用 1.5×IQR 规则识别，仅用于检查，不自动删除。")

        section("类别分布")
        class_frame = pd.DataFrame(
            {
                "类别": list(report["class_counts"].keys()),
                "样本数": list(report["class_counts"].values()),
                "占比(%)": list(report["class_pct"].values()),
            }
        )
        data_table(class_frame)
        st.bar_chart(class_frame.set_index("类别")["样本数"], height=240, horizontal=True)

        st.download_button(
            "下载数据质量报告 JSON",
            data=json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="dataset_report.json",
            mime="application/json",
        )

    with sub_stats:
        section("描述性统计", "pandas describe() 的实际计算结果。")
        describe = pd.DataFrame(report["describe"]).T
        describe.index.name = "特征"
        st.dataframe(describe, use_container_width=True)
        section("特征范围")
        ranges = pd.DataFrame(report["feature_ranges"]).T.reset_index().rename(
            columns={"index": "特征", "min": "最小值", "max": "最大值", "mean": "均值"}
        )
        data_table(ranges)

    with sub_plots:
        section("按类别的特征分布", "箱线图展示每个特征在 Safe / Aggressive / Distracted 下的分布。")
        if st.button("生成 / 刷新分布图", type="primary"):
            path = save_feature_distributions(
                df, cfg, paths["figures_dir"] / "feature_distributions.png"
            )
            st.session_state["feature_dist_plot"] = str(path)
        plot_path = st.session_state.get("feature_dist_plot")
        if plot_path:
            st.image(plot_path, use_container_width=True)
        else:
            existing = paths["figures_dir"] / "feature_distributions.png"
            if existing.exists():
                st.image(str(existing), use_container_width=True)
            else:
                st.info("点击按钮生成分布图；图片会保存到 artifacts/figures/。")
        st.caption("图中使用英文轴标签以避免服务器缺少中文字体；页面说明为中文。")

# ---------------------------------------------------------------------------
# 训练与评估
# ---------------------------------------------------------------------------
with tab_model:
    st.markdown('<div class="section-title">训练配置</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi(
            "训练 / 验证 / 测试",
            " / ".join(f"{v:,}" for v in bundle["sizes"].values()),
            "固定划分，互不重叠",
            tone="compact",
        )
    with c2:
        kpi("随机种子", str(bundle["split_seed"]), "保证可复现", tone="compact")
    with c3:
        kpi("树数量上限", str(cfg["model"]["n_estimators"]), "达到即停止", tone="compact")
    with c4:
        kpi("早停轮数", str(cfg["model"].get("early_stopping_rounds", 0)), "监控验证集", tone="compact")

    with st.expander("查看完整模型参数与防泄漏说明"):
        st.json(
            {
                "model": cfg["model"],
                "split": cfg["split"],
                "features": cfg["data"]["features"],
                "target": target,
            }
        )
        st.caption(
            "预处理器：本数据集特征均为数值型，仅做数值化转换；不做需要拟合的归一化/编码，"
            "因此不存在预处理器在测试集上拟合的问题。LightGBM 直接使用训练集拟合，"
            "验证集用于 early stopping，测试集不参与任何参数或阈值选择。"
        )

    if st.session_state.get("active_data_path"):
        st.info(
            "当前使用上传的数据文件。训练结果与模型会覆盖 artifacts/models/ 下的默认模型；"
            "如需恢复演示数据结果，请切换回内置数据后重新训练。"
        )

    model_exists = bool(status["exists"])

    def run_training() -> None:
        progress = st.progress(0, text="准备训练…")
        try:
            progress.progress(15, text="划分数据并训练 LightGBM…")
            trained_new, metrics, split = model_service.train(split=bundle["split"], save=True)
            progress.progress(85, text="保存模型、指标与告警阈值…")
            message = (
                f"训练完成：测试集 Accuracy={metrics['test']['accuracy']:.4f}，"
                f"Macro-F1={metrics['test']['f1_macro']:.4f}"
            )
            st.session_state["last_training_message"] = message
            st.session_state["_trained_this_session"] = True
            # 训练后让控制台重新加载新模型
            st.session_state.pop("_console_engine", None)
            progress.progress(100, text="完成")
            st.success(message)
        except Exception as exc:  # pragma: no cover - 界面兜底
            progress.empty()
            st.exception(exc)
            st.stop()

    @st.dialog("重新训练模型？")
    def confirm_retrain() -> None:
        st.write("重新训练会覆盖当前模型与告警阈值（阈值会重新在验证集上校准）。")
        left, right = st.columns(2)
        if left.button("确定重新训练", type="primary", use_container_width=True):
            st.session_state["_do_retrain"] = True
            st.rerun()
        if right.button("取消", use_container_width=True):
            st.rerun()

    train_label = "重新训练模型" if model_exists else "训练模型"
    left, right = st.columns([1, 2])
    with left:
        train_clicked = st.button(train_label, type="primary", use_container_width=True)
    with right:
        if model_exists:
            chip("模型已训练", "done")
            st.caption("再次训练前会弹出确认，避免误覆盖。")
        else:
            chip("模型未训练", "todo")
            st.caption("点击后依次执行：划分 → 训练（验证集早停）→ 评估 → 保存模型与阈值。")

    if train_clicked:
        if model_exists:
            confirm_retrain()
        else:
            run_training()

    if st.session_state.pop("_do_retrain", False):
        run_training()

    if st.session_state.get("last_training_message") and not train_clicked:
        metrics_payload = model_metrics_payload()
        status = model_service.status()

    if not status["exists"]:
        st.warning("尚未训练模型。点击上方按钮进行训练，完成后本页会显示真实评估指标。")
        st.stop()

    trained = get_model(required=True)
    if metrics_payload is None:
        st.error("模型存在，但找不到指标文件；请重新训练。")
        st.stop()

    test_metrics = metrics_payload["test"]
    validation_metrics = metrics_payload["validation"]
    train_metrics = metrics_payload["train"]

    st.markdown('<div class="section-title">测试集核心指标</div>', unsafe_allow_html=True)
    cols = st.columns(5)
    cols[0].metric("Accuracy", f"{test_metrics['accuracy']:.4f}")
    cols[1].metric("Macro Precision", f"{test_metrics['precision_macro']:.4f}")
    cols[2].metric("Macro Recall", f"{test_metrics['recall_macro']:.4f}")
    cols[3].metric("Macro-F1", f"{test_metrics['f1_macro']:.4f}")
    cols[4].metric("测试样本", f"{test_metrics['n_samples']:,}")

    st.caption(
        f"模型训练时间：{(status.get('meta') or {}).get('trained_at', '—')}　·　"
        f"LightGBM best_iteration：{metrics_payload.get('lightgbm_best_iteration', '—')}"
    )

    tab_metrics, tab_confusion, tab_importance = st.tabs(["分类指标", "混淆矩阵", "特征重要性"])

    with tab_metrics:
        section("测试集各类别 Precision / Recall / F1")
        data_table(model_service.metrics_table(test_metrics), float_fmt="{:.4f}")
        section("各类别 Recall 对比")
        recall_frame = pd.DataFrame(
            {
                "类别": list(test_metrics["per_class_recall"].keys()),
                "Recall": list(test_metrics["per_class_recall"].values()),
            }
        )
        st.bar_chart(recall_frame.set_index("类别"), height=220, horizontal=True)

        with st.expander("训练集 / 验证集 / 测试集指标对照（用于检查过拟合，不用于调参）"):
            rows = []
            for split_name, metric in (
                ("train", train_metrics),
                ("validation", validation_metrics),
                ("test", test_metrics),
            ):
                row = {
                    "split": split_name,
                    "accuracy": metric["accuracy"],
                    "precision_macro": metric["precision_macro"],
                    "recall_macro": metric["recall_macro"],
                    "f1_macro": metric["f1_macro"],
                }
                row.update({f"recall_{k}": v for k, v in metric["per_class_recall"].items()})
                rows.append(row)
            data_table(pd.DataFrame(rows), float_fmt="{:.4f}")

        section("告警阈值（验证集校准）")
        current_thresholds = alert_service.thresholds()
        data_table(alert_service.thresholds_frame(), float_fmt="{:.4g}")
        st.caption(f"来源：{current_thresholds.get('source')}；测试集未参与阈值校准。")

    with tab_confusion:
        section("测试集混淆矩阵")
        path = paths["figures_dir"] / "confusion_matrix_test.png"
        if path.exists():
            st.image(str(path), use_container_width=False, width=560)
        else:
            st.info("混淆矩阵图尚未生成，请重新训练模型。")
        st.caption("行 = 真实类别，列 = 预测类别；数值为测试集样本数，颜色越深样本越多。")

    with tab_importance:
        section("LightGBM 特征重要性（gain）")
        importance = model_service.importance(trained)
        data_table(importance, float_fmt="{:.2f}")
        fig = paths["figures_dir"] / "feature_importance.png"
        if fig.exists():
            st.image(str(fig), use_container_width=True)

    section("模型文件")
    st.code(
        f"{resolve_path(cfg, 'paths.model_dir') / MODEL_FILENAME}\n"
        f"{resolve_path(cfg, 'paths.model_dir') / 'model_meta.json'}\n"
        f"{resolve_path(cfg, 'paths.model_dir') / 'alert_thresholds.json'}",
        language="text",
    )
