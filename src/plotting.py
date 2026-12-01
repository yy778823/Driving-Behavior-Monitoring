"""实验与界面共用的 Matplotlib/Seaborn 绘图函数。

图中统一使用英文轴标签，避免不同操作系统缺少中文字体导致方块字；
界面文字仍为中文。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# 允许受限环境/服务器把字体缓存写到项目内，避免用户目录不可写导致告警
_MPL_CACHE = Path(__file__).resolve().parents[1] / "artifacts" / ".mplcache"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_MPL_CACHE)

import matplotlib

matplotlib.use("Agg")  # 无界面环境下也能保存图片

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import all_features, label_order

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.unicode_minus": False,
        # 使用中文后备字体：Windows 上优先微软雅黑，否则回退黑体/苹方，
        # 使拓扑图中的中文节点名（车辆运动/驾驶操作等）不再显示为方块字。
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Microsoft YaHei",
            "SimHei",
            "PingFang SC",
            "Noto Sans CJK SC",
            "DejaVu Sans",
            "Arial",
        ],
    }
)

COLORS = {"Safe": "#2E8B57", "Aggressive": "#D9534F", "Distracted": "#E6A23C"}


def _path(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_confusion_matrix(
    metrics: dict[str, Any],
    path: str | Path,
    title: str = "Confusion matrix",
) -> Path:
    labels = metrics.get("labels") or ["Safe", "Aggressive", "Distracted"]
    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        annot_kws={"fontsize": 12},
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    fig.tight_layout()
    out = _path(path)
    fig.savefig(out)
    plt.close(fig)
    return out


def save_feature_importance(
    importance: pd.DataFrame,
    path: str | Path,
    top_n: int = 10,
    title: str = "LightGBM feature importance (gain)",
) -> Path:
    frame = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(frame["feature"], frame["gain_pct"], color="#4C72B0")
    ax.set_xlabel("Share of total gain (%)")
    ax.set_title(title)
    for y, value in enumerate(frame["gain_pct"]):
        ax.text(value + max(frame["gain_pct"].max() * 0.01, 0.05), y, f"{value:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, max(frame["gain_pct"].max() * 1.15, 1))
    fig.tight_layout()
    out = _path(path)
    fig.savefig(out)
    plt.close(fig)
    return out


def save_class_distribution(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    path: str | Path,
) -> Path:
    target = cfg["data"]["target"]
    labels = label_order(cfg)
    counts = df[target].value_counts().reindex(labels).fillna(0)
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    bars = ax.bar(labels, counts.values, color=[COLORS.get(label, "#888888") for label in labels])
    ax.set_ylabel("Samples")
    ax.set_title("Driving behavior class distribution")
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{int(value)}", ha="center", va="bottom")
    ax.set_ylim(0, max(counts.max() * 1.15, 1))
    fig.tight_layout()
    out = _path(path)
    fig.savefig(out)
    plt.close(fig)
    return out


def save_feature_distributions(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    path: str | Path,
) -> Path:
    """按类别绘制每个特征的分布（箱线图），用于数据分析页与报告。"""

    features = all_features(cfg)
    labels = label_order(cfg)
    n_cols = 2
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 2.4 * n_rows))
    axes = np.asarray(axes).reshape(-1)
    for ax, feature in zip(axes, features):
        sns.boxplot(
            data=df,
            x=cfg["data"]["target"],
            y=feature,
            order=labels,
            palette=COLORS,
            ax=ax,
            width=0.6,
            fliersize=1.5,
        )
        ax.set_title(feature, fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=8)
    for ax in axes[len(features) :]:
        ax.axis("off")
    fig.suptitle("Feature distributions by driving behavior", y=1.005, fontsize=13)
    fig.tight_layout()
    out = _path(path)
    fig.savefig(out)
    plt.close(fig)
    return out


def save_loss_rate_comparison(
    summary: pd.DataFrame,
    metrics: list[str],
    path: str | Path,
) -> Path:
    """Experiment 2: 指标随丢包率变化。"""

    metrics = [metric for metric in metrics if f"{metric}_mean" in summary.columns]
    n_rows = int(np.ceil(len(metrics) / 2))
    fig, axes = plt.subplots(n_rows, 2, figsize=(10, 3.4 * n_rows))
    axes = np.asarray(axes).reshape(-1)
    for ax, metric in zip(axes, metrics):
        ax.errorbar(
            summary["loss_rate"] * 100,
            summary[f"{metric}_mean"],
            yerr=summary.get(f"{metric}_std"),
            marker="o",
            capsize=4,
            color="#4C72B0",
        )
        ax.set_xlabel("Configured packet loss rate (%)")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} vs packet loss")
        ax.set_xticks(summary["loss_rate"] * 100)
        ax.grid(True, alpha=0.3)
    for ax in axes[len(metrics) :]:
        ax.axis("off")
    fig.tight_layout()
    out = _path(path)
    fig.savefig(out)
    plt.close(fig)
    return out


def save_topology(cfg: dict[str, Any], path: str | Path, loss_rate: float | None = None) -> Path:
    """绘制单跳星型拓扑示意图（示意图，不是真实网络测量）。"""

    from .config import feature_groups

    groups = feature_groups(cfg)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    gateway = (8.6, 3.0)
    ax.scatter(*gateway, s=900, marker="s", color="#2F4B7C", zorder=3)
    ax.text(gateway[0], gateway[1] - 0.55, "Gateway\n(aggregation)", ha="center", va="top", fontsize=9)

    ys = np.linspace(1.0, 5.0, len(groups))
    for y, (key, group) in zip(ys, groups.items()):
        node = (1.7, y)
        ax.scatter(*node, s=700, color="#4C9F70", zorder=3)
        ax.text(
            node[0] - 0.25,
            y,
            f"{group['node_id']}\n{group['name']}",
            ha="right",
            va="center",
            fontsize=8,
        )
        ax.annotate(
            "",
            xy=gateway,
            xytext=node,
            arrowprops=dict(arrowstyle="->", color="#777777", lw=1.2, shrinkA=12, shrinkB=12),
        )
        ax.text(
            (node[0] + gateway[0]) / 2,
            y + 0.18,
            "single hop",
            ha="center",
            fontsize=7,
            color="#666666",
        )

    subtitle = "Star topology: 4 virtual sensor nodes -> 1 gateway"
    if loss_rate is not None:
        subtitle += f"   |   configured loss = {loss_rate * 100:.0f}%"
    ax.set_title(subtitle, fontsize=11)
    ax.text(
        0.01,
        0.02,
        "Logical Python simulation of table data - not real wireless hardware or protocol testing.",
        transform=ax.transAxes,
        fontsize=7,
        color="#777777",
    )
    out = _path(path)
    fig.savefig(out)
    plt.close(fig)
    return out
