"""按系统使用流程图风格绘制时序图与 UML 类图。

输出到 E:\大四上\无线传感：
- 03_驾驶行为监测时序图_新版.png/svg/pdf
- 04_系统UML类图_新版.png/svg/pdf
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "artifacts" / ".mplcache"))
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "path"
matplotlib.rcParams["axes.unicode_minus"] = False

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"

NAVY = "#12305A"
BLUE = "#1E5AA8"
BLUE_FILL = "#DCE9F7"
BLUE_HDR = "#C9DCF2"
TEAL = "#0F6B66"
TEAL_FILL = "#E3F3F0"
TEAL_HDR = "#CBE8E3"
ORANGE = "#BC3C08"
ORANGE_FILL = "#FDE9D9"
ORANGE_HDR = "#F8D3B9"
GREEN = "#2F7D32"
GREEN_FILL = "#E6F2E6"
PURPLE = "#5B4B8A"
PURPLE_FILL = "#EEEAF8"
PURPLE_HDR = "#DCD4EF"
AMBER = "#B7791F"
AMBER_FILL = "#FFF4D6"
GRAY = "#5B6770"
LIGHT = "#F7FAFD"
WHITE = "#FFFFFF"


def _new_axes():
    fig = plt.figure(figsize=(16, 32 / 3), facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _fp(size, bold=False):
    return FontProperties(fname=FONT_B if bold else FONT, size=size)


def _text(ax, x, y, s, size=7, color=NAVY, bold=False, ha="center", va="center", **kw):
    ax.text(x, y, s, fontproperties=_fp(size, bold), color=color,
            ha=ha, va=va, zorder=6, **kw)


def _header(ax, title, subtitle, tag):
    _text(ax, 6, 96.2, title, size=18, color=NAVY, bold=True, ha="left")
    _text(ax, 6, 91.8, subtitle, size=9.0, color=GRAY, ha="left")
    _text(ax, 145, 96.2, tag, size=7.6, color=GRAY, ha="right")


def _save(fig, outdir: Path, stem: str):
    outdir.mkdir(parents=True, exist_ok=True)
    out = []
    for ext, kw in (("png", dict(dpi=300, facecolor=WHITE)),
                    ("svg", dict(facecolor=WHITE)),
                    ("pdf", dict(facecolor=WHITE))):
        path = outdir / f"{stem}.{ext}"
        fig.savefig(path, **kw)
        out.append(path)
    plt.close(fig)
    return out


def _round(ax, x, y, w, h, text, fill=BLUE_FILL, edge=BLUE, size=7.0,
           dashed=False, bold=False, rounding=0.9):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
        facecolor=fill, edgecolor=edge, linewidth=1.25,
        linestyle=(0, (4, 3)) if dashed else "-", zorder=2,
    ))
    _text(ax, x + w / 2, y + h / 2, text, size=size, color=NAVY, bold=bold)


def _capsule(ax, x, y, w, h, text, fill=TEAL_FILL, edge=TEAL, size=7.2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h/2}",
        facecolor=fill, edgecolor=edge, linewidth=1.3, zorder=2,
    ))
    _text(ax, x + w / 2, y + h / 2, text, size=size, color=NAVY)


def _diamond(ax, x, y, w, h, text, fill=AMBER_FILL, edge=ORANGE, size=7.0):
    pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, lw=1.2, zorder=2))
    _text(ax, x, y, text, size=size, color=NAVY)


def _arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.0, dashed=False, filled=True):
    style = "-|>" if filled else "->"
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=8,
        color=color, lw=lw, linestyle=(0, (3, 2)) if dashed else "-",
        shrinkA=0, shrinkB=0, zorder=4,
    ))


def _path_arrow(ax, pts, color=NAVY, lw=1.0, dashed=False, filled=True):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw,
                linestyle=(0, (3, 2)) if dashed else "-", zorder=4)
    _arrow(ax, *pts[-2], *pts[-1], color=color, lw=lw, dashed=dashed, filled=filled)



def _composition(ax, start, end, color=GRAY):
    """UML 组合：实线 + 整体端实心菱形，不画箭头。"""
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1
    length = (dx * dx + dy * dy) ** 0.5 or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    far = (x1 + ux * 1.5, y1 + uy * 1.5)
    side1 = (x1 + ux * 0.75 + px * 0.45, y1 + uy * 0.75 + py * 0.45)
    side2 = (x1 + ux * 0.75 - px * 0.45, y1 + uy * 0.75 - py * 0.45)
    ax.add_patch(Polygon([start, side1, far, side2], closed=True,
                         facecolor=color, edgecolor=color, lw=0.6, zorder=5))
    ax.plot([far[0], x2], [far[1], y2], color=color, lw=0.95, zorder=1)


def _frame(ax, x, y, w, h, label):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=GRAY,
                           lw=0.9, linestyle=(0, (4, 3)), zorder=1))
    # UML frame pentagon label
    tw = min(w - 1.0, max(9.0, 4.0 + len(label) * 0.78))
    ax.add_patch(Polygon([(x, y + h), (x + 0.4, y + h + 2.0),
                          (x + tw - 1.0, y + h + 2.0), (x + tw, y + h + 1.1),
                          (x + tw, y + h)], closed=True, facecolor=WHITE,
                         edgecolor=GRAY, lw=0.8, zorder=2))
    _text(ax, x + 0.7, y + h + 1.0, label, size=6.6, color=NAVY, ha="left",
          bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.8))


def _act(ax, x, y_top, y_bottom, color=BLUE_FILL, edge=BLUE):
    ax.add_patch(Rectangle((x - 0.7, y_bottom), 1.4, y_top - y_bottom,
                           facecolor=color, edgecolor=edge, lw=0.9, zorder=3))


def _self(ax, x, y, label):
    _path_arrow(ax, [(x, y), (x + 4.2, y), (x + 4.2, y - 2.6), (x, y - 2.6)])
    _text(ax, x + 4.8, y - 1.3, label, size=5.7, color=NAVY, ha="left")


def draw_sequence(outdir: Path):
    fig, ax = _new_axes()
    _header(
        ax,
        "图 3  驾驶行为监测与三级告警时序图",
        "UML 2.5 时序图 · 对应监测主链：选择样本 → 可选丢包仿真 → 风险预测 → 风险评分 → 分级告警 → 日志",
        "UML 2.5",
    )

    parts = [
        ("用户", "«actor»", GREEN_FILL, GREEN, 15),
        ("监测页面", "«boundary» MonitorPage", BLUE_FILL, BLUE, 38),
        ("WSN 仿真器", "«service» WSSimulator", TEAL_FILL, TEAL, 61),
        ("模型服务", "«service» ModelService", BLUE_FILL, BLUE, 84),
        ("告警引擎", "«service» AlertService", ORANGE_FILL, ORANGE, 107),
        ("告警日志", "«entity» AlertLog", PURPLE_FILL, PURPLE, 130),
    ]
    top, h = 82.0, 8.2
    for name, st, fill, edge, cx in parts:
        ax.add_patch(FancyBboxPatch(
            (cx - 10.6, top), 21.2, h, boxstyle="round,pad=0,rounding_size=0.9",
            facecolor=fill, edgecolor=edge, lw=1.2, zorder=2,
        ))
        _text(ax, cx, top + 5.3, name, size=7.6, color=NAVY, bold=True)
        _text(ax, cx, top + 2.2, st, size=5.5, color=GRAY)
        ax.plot([cx, cx], [top - 1.0, 11.0], color=GRAY, lw=0.65,
                linestyle=(0, (3, 3)), zorder=1)

    # 激活期
    _act(ax, 38, 77.0, 14.0)
    _act(ax, 61, 67.9, 61.2)
    _act(ax, 84, 55.4, 48.8)
    _act(ax, 107, 45.3, 34.3)
    _act(ax, 130, 21.5, 18.3, color=PURPLE_FILL, edge=PURPLE)

    # 1/2 进入页面并选择样本
    _arrow(ax, 15, 76.6, 37.3, 76.6)
    _text(ax, 25.5, 77.7, "1 进入驾驶行为监测页面", size=5.8, color=GRAY)
    _arrow(ax, 15, 73.2, 37.3, 73.2)
    _text(ax, 25.5, 74.3, "2 选择预测样本", size=5.8, color=GRAY)

    # opt：可选 WSN 丢包/故障
    _frame(ax, 24.0, 58.8, 44.0, 11.7, "opt [丢包/故障模拟]")
    _arrow(ax, 38, 67.9, 60.3, 67.9)
    _text(ax, 49.0, 69.0, "3 simulate_dataframe(loss, delay, seed)", size=5.5, color=GRAY)
    _self(ax, 61, 64.9, "4 丢包 / 时延 / 节点故障")
    _arrow(ax, 60.3, 61.4, 38, 61.4, dashed=True, filled=False)
    _text(ax, 49.0, 62.5, "5 merged 特征（缺失保留 NaN）", size=5.5, color=GRAY)

    # 预测
    _arrow(ax, 38, 55.4, 83.3, 55.4)
    _text(ax, 60.0, 56.5, "6 predict_proba_frame(features)", size=5.7, color=GRAY)
    _self(ax, 84, 52.8, "7 原生缺失值推理")
    _arrow(ax, 83.3, 49.2, 38, 49.2, dashed=True, filled=False)
    _text(ax, 60.0, 50.3, "8 p_Safe / p_Agg / p_Dist（三类概率）", size=5.7, color=GRAY)

    # 评分与告警
    _arrow(ax, 38, 45.6, 106.3, 45.6)
    _text(ax, 72.0, 46.7, "9 assess_record(record, probabilities, thresholds)", size=5.7, color=GRAY)
    _self(ax, 107, 42.0, "10 计算 R = P(Agg) + P(Dis)")
    _self(ax, 107, 37.8, "11 阈值映射 + 规则合并（L1–L3）")
    _arrow(ax, 106.3, 34.6, 38, 34.6, dashed=True, filled=False)
    _text(ax, 72.0, 35.7, "12 Assessment(level, reasons, completeness)", size=5.7, color=GRAY)

    # 显示
    _arrow(ax, 37.3, 31.0, 15, 31.0, dashed=True, filled=False)
    _text(ax, 26.0, 32.1, "13 显示风险评分、等级与触发原因", size=5.8, color=GRAY)

    # opt：写入/导出
    _frame(ax, 8.0, 13.0, 129.0, 14.5, "opt [用户确认写入 / 导出]")
    _arrow(ax, 15, 25.0, 37.3, 25.0)
    _text(ax, 26.0, 26.1, "14 确认写入 / 导出", size=5.8, color=GRAY)
    _arrow(ax, 38, 21.6, 129.3, 21.6)
    _text(ax, 84.0, 22.7, "15 append(record)", size=5.7, color=GRAY)
    _arrow(ax, 129.3, 18.6, 38, 18.6, dashed=True, filled=False)
    _text(ax, 84.0, 19.7, "16 写入成功", size=5.7, color=GRAY)
    _arrow(ax, 37.3, 15.4, 15, 15.4, dashed=True, filled=False)
    _text(ax, 26.0, 16.5, "17 导出 / 下载日志", size=5.8, color=GRAY)

    # 图例
    ax.add_patch(FancyBboxPatch((5, 3.2), 140, 6.4, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=WHITE, edgecolor=GRAY, lw=0.8,
                                linestyle=(0, (4, 3)), zorder=1))
    _text(ax, 7.5, 6.4, "图例", size=6.2, color=GRAY, ha="left")
    _arrow(ax, 18, 6.4, 30, 6.4)
    _text(ax, 31.5, 6.4, "同步消息", size=5.8, color=GRAY, ha="left")
    _arrow(ax, 49, 6.4, 61, 6.4, dashed=True, filled=False)
    _text(ax, 62.5, 6.4, "返回消息", size=5.8, color=GRAY, ha="left")
    ax.add_patch(Rectangle((80, 5.1), 2.0, 2.6, facecolor=BLUE_FILL, edgecolor=BLUE, lw=0.8, zorder=3))
    _text(ax, 83.0, 6.4, "激活期", size=5.8, color=GRAY, ha="left")
    ax.add_patch(Rectangle((99, 4.8), 9, 3.2, facecolor="none", edgecolor=GRAY, lw=0.8,
                           linestyle=(0, (4, 3)), zorder=2))
    _text(ax, 109.0, 6.4, "组合片段（opt / alt）", size=5.8, color=GRAY, ha="left")

    _text(ax, 6, 1.4,
          "说明：WSN 仿真器为 Python 表格逻辑仿真，不是真实无线硬件或协议测试；"
          "风险评分表示模型对风险行为类别的预测倾向，不代表事故概率。",
          size=5.8, color=GRAY, ha="left")
    return _save(fig, outdir, "03_驾驶行为监测时序图_新版")


def _class_box(ax, x, y, w, h, name, stereo, attrs, ops, hdr_fill, hdr_edge, body=LIGHT):
    # 外框
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.55",
                                facecolor=body, edgecolor=hdr_edge, lw=1.0, zorder=2))
    # 标题带
    ax.add_patch(FancyBboxPatch((x, y + h - 3.7), w, 3.7, boxstyle="round,pad=0,rounding_size=0.55",
                                facecolor=hdr_fill, edgecolor=hdr_edge, lw=1.0, zorder=3))
    _text(ax, x + w / 2, y + h - 1.45, name, size=6.5, color=NAVY, bold=True)
    if stereo:
        _text(ax, x + w / 2, y + h - 3.0, stereo, size=4.8, color=GRAY)
    # 分隔线
    ax.plot([x, x + w], [y + h - 3.7, y + h - 3.7], color=hdr_edge, lw=0.7, zorder=4)
    # 属性区：标题下到操作区上
    op_top = y + h - 3.7 - max(3.2, (len(attrs) * 1.55 + 0.9) if attrs else 3.2)
    ax.plot([x, x + w], [op_top, op_top], color=hdr_edge, lw=0.6, zorder=4)
    if attrs:
        _text(ax, x + 1.0, y + h - 4.7, "\n".join(attrs), size=5.0, color=NAVY,
              ha="left", va="top", linespacing=1.32)
    if ops:
        _text(ax, x + 1.0, op_top - 0.7, "\n".join(ops), size=4.9, color=NAVY,
              ha="left", va="top", linespacing=1.30)


def draw_class(outdir: Path):
    fig, ax = _new_axes()
    _header(
        ax,
        "图 4  系统 UML 类图",
        "UML 2.5 类图 · 服务层与领域模型对应 src/ 实现；只保留代码可验证的组合、聚合与依赖",
        "UML 2.5",
    )

    # 面板
    ax.add_patch(FancyBboxPatch((3.5, 64.5), 143, 19.5, boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor="#F7FBFF", edgecolor="#B9CCE3", lw=0.8, zorder=0))
    _text(ax, 6, 82.4, "服务层 / Service Layer", size=7.0, color=BLUE, bold=True, ha="left")
    ax.add_patch(FancyBboxPatch((3.5, 13.0), 143, 42.0, boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor="#F6FBF9", edgecolor="#BCDCD5", lw=0.8, zorder=0))
    ax.add_patch(Rectangle((5.6, 51.2), 34.0, 3.3, facecolor="#F6FBF9",
                           edgecolor="none", zorder=5))
    _text(ax, 6, 52.8, "领域模型层 / Domain Model", size=7.0, color=TEAL, bold=True, ha="left")

    service = [
        ("DataService", "«service»", [],
         ["+ load_dataset(cfg, path)", "+ validate_dataset(df)",
          "+ split_dataset(df, cfg)", "+ dataset_report(df)"], BLUE_HDR, BLUE),
        ("ModelService", "«service»", [],
         ["+ train_model(train, val)", "+ predict_proba_frame(model, df)",
          "+ evaluate_model(model, df)", "+ save_model() / load_model()"], BLUE_HDR, BLUE),
        ("WSSimulator", "«service»", [],
         ["+ build_nodes(cfg)", "+ simulate_dataframe(df, ...)",
          "+ stats_table(stats)"], TEAL_HDR, TEAL),
        ("AlertService", "«service»", [],
         ["+ calibrate_thresholds(...)", "+ assess_record(row, probs)",
          "+ assess_dataframe(df, pred)"], ORANGE_HDR, ORANGE),
        ("ExperimentService", "«service»", [],
         ["+ run_experiment_1/2/3()", "+ run_all_experiments()",
          "+ write_experiment_manifest()"], PURPLE_HDR, PURPLE),
        ("Dashboard", "«service»", [],
         ["+ render_overview()", "+ render_monitor()",
          "+ render_experiments()"], BLUE_HDR, BLUE),
    ]
    sw, sgap = 22.8, 1.5
    for i, (name, st, attrs, ops, hf, he) in enumerate(service):
        _class_box(ax, 4.5 + i * (sw + sgap), 66.0, sw, 14.0, name, st, attrs, ops, hf, he)

    domain = [
        ("SplitResult", "«dataclass»",
         ["+ train: DataFrame", "+ validation: DataFrame", "+ test: DataFrame", "+ seed: int"], []),
        ("TrainedModel", "«dataclass»",
         ["- model: LGBMClassifier", "+ features: list[str]", "+ classes: list[str]",
          "+ trained_at: datetime", "+ params: dict", "+ data_summary: dict"], []),
        ("SensorNode", "«dataclass»",
         ["+ node_id: str", "+ name: str", "+ features: tuple[str, ...]"], []),
        ("WSNResult", "«dataclass»",
         ["+ merged: DataFrame", "+ packet_log: DataFrame", "+ stats: dict", "+ config: dict"], []),
        ("Rule", "«dataclass»",
         ["+ id: str", "+ field: str", "+ operator: str", "+ value: float",
          "+ severity: int", "+ label: str", "+ message: str"], []),
        ("Assessment", "«dataclass»",
         ["+ risk_score: float", "+ model_level: int", "+ rule_level: int",
          "+ level: int", "+ level_label: str", "+ reasons: list[str]",
          "+ triggered_rules: list", "+ unavailable_rules: list",
          "+ missing_features: list", "+ feature_completeness: float"], []),
        ("AlertLog", "«entity»",
         ["- path: Path", "+ COLUMNS: list[str]"],
         ["+ append(record)", "+ load() / filter()", "+ export(path)"]),
    ]
    dw, dgap = 19.0, 1.6
    for i, (name, st, attrs, ops) in enumerate(domain):
        h = 22.0 if name in ("TrainedModel", "Assessment", "Rule") else 19.0
        if name == "AlertLog":
            h = 22.0
        _class_box(ax, 5.0 + i * (dw + dgap), 17.0, dw, h, name, st, attrs, ops,
                   TEAL_HDR, TEAL)

    # 依赖 / 组合 / 聚合
    # DataService -> SplitResult
    _arrow(ax, 15.9, 66.0, 14.5, 36.0, dashed=True, filled=False)
    _text(ax, 10.0, 58.0, "«create»", size=5.2, color=GRAY, ha="left")
    # ModelService -> TrainedModel
    _arrow(ax, 39.8, 66.0, 32.0, 39.0, dashed=True, filled=False)
    _text(ax, 36.5, 58.0, "«create»", size=5.2, color=GRAY, ha="left")
    # WSSimulator *-- SensorNode
    # WSSimulator *-- SensorNode（实线 + 实心组合菱形，不加箭头）
    _composition(ax, (63.7, 66.0), (55.0, 36.0))
    _text(ax, 56.3, 38.0, "1 .. 4", size=5.2, color=GRAY, ha="left")
    # AlertService -> Rule / Assessment
    _arrow(ax, 87.6, 66.0, 78.0, 36.0, dashed=True, filled=False)
    _text(ax, 76.0, 58.0, "«create»", size=5.2, color=GRAY, ha="left")
    _arrow(ax, 90.0, 66.0, 96.0, 39.0, dashed=True, filled=False)
    _text(ax, 96.0, 58.0, "«create»", size=5.2, color=GRAY, ha="left")
    # Dashboard -> AlertLog
    _arrow(ax, 136.0, 66.0, 136.0, 39.0, dashed=True, filled=False)
    _text(ax, 130.0, 58.0, "读取 / 导出", size=5.0, color=GRAY, ha="left")
    # AlertLog o-- Assessment
    ax.plot([96.0, 96.0], [17.0, 14.8], color=GRAY, lw=0.9, zorder=1)
    ax.plot([96.0, 136.0], [14.8, 14.8], color=GRAY, lw=0.9, zorder=1)
    ax.plot([136.0, 136.0], [14.8, 17.0], color=GRAY, lw=0.9, zorder=1)
    ax.add_patch(Polygon([(136.0, 17.0), (135.0, 18.1), (136.0, 19.2), (137.0, 18.1)],
                         closed=True, facecolor=WHITE, edgecolor=GRAY, lw=0.8, zorder=4))
    _text(ax, 115.0, 13.8, "记录 0..*", size=5.0, color=GRAY)

    # 图例
    ax.add_patch(FancyBboxPatch((5, 3.0), 140, 6.0, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=WHITE, edgecolor=GRAY, lw=0.8,
                                linestyle=(0, (4, 3)), zorder=1))
    _text(ax, 7.5, 6.0, "图例", size=6.0, color=GRAY, ha="left")
    _text(ax, 18, 6.0, "+ 公共    - 私有", size=5.6, color=GRAY, ha="left")
    _text(ax, 50, 6.0, "«service» 服务类", size=5.6, color=GRAY, ha="left")
    _text(ax, 82, 6.0, "◆—— 组合 / ◇—— 聚合", size=5.6, color=GRAY, ha="left")
    _text(ax, 118, 6.0, "--> 依赖 / «create»", size=5.6, color=GRAY, ha="left")

    _text(ax, 6, 1.3,
          "说明：类图按 src/data.py、src/model.py、src/wsn.py、src/alerts.py、src/experiments.py 与 ui/ 页面的实际职责抽象；"
          "WSN 为表格逻辑仿真，风险评分不是事故概率。",
          size=5.8, color=GRAY, ha="left")
    return _save(fig, outdir, "04_系统UML类图_新版")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("sequence", "class", "all"), default="all")
    ap.add_argument("--outdir", default=r"E:\大四上\无线传感")
    args = ap.parse_args()
    out = Path(args.outdir)
    produced = []
    if args.only in ("sequence", "all"):
        produced += draw_sequence(out)
    if args.only in ("class", "all"):
        produced += draw_class(out)
    print("生成完成：")
    for p in produced:
        print(f"  {p}")


if __name__ == "__main__":
    main()
