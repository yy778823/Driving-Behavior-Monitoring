# -*- coding: utf-8 -*-
"""Generate standards-oriented system diagrams for the thesis/report.

Outputs (PNG/SVG/PDF) to E:\大四上\无线传感 by default:
  1. 系统流程图       ISO 5807 flowchart symbols
  2. 系统时序图       UML 2.5 sequence diagram
  3. 系统UML类图      UML 2.5 class diagram

The diagrams describe the implementation in this repository.  They are
illustrations, not runtime screenshots.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "path"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

# --------------------------------------------------------------------------
# Global visual language
# --------------------------------------------------------------------------
FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT = FontProperties(fname=FONT_REG)
FONT_B = FontProperties(fname=FONT_BOLD)

INK = "#1F2937"
MUTED = "#5B6770"
ARROW = "#3E4C59"
WHITE = "#FFFFFF"

NAVY = "#1F3A5F"
BLUE = "#2E6DA4"
BLUE_FILL = "#EAF2F8"
TEAL = "#237A6E"
TEAL_FILL = "#E8F6F3"
ORANGE = "#C0563B"
ORANGE_FILL = "#FDEDE8"
PURPLE = "#5B437A"
PURPLE_FILL = "#F0EBF8"
AMBER = "#9A6700"
AMBER_FILL = "#FFF4D6"
GRAY = "#5C677D"
GRAY_FILL = "#F4F6F7"


def _text(ax, x, y, s, size=9, color=INK, bold=False, ha="center", va="center",
          zorder=6, **kw):
    return ax.text(
        x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=zorder,
        fontproperties=FONT_B if bold else FONT, linespacing=1.32, **kw
    )


def _arrow(ax, p1, p2, label=None, color=ARROW, lw=1.15, ls="-",
           rad=0.0, label_xy=None, label_size=8, zorder=5):
    patch = FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=11.5, linewidth=lw,
        color=color, linestyle=ls, shrinkA=0, shrinkB=0,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(patch)
    if label:
        x = (p1[0] + p2[0]) / 2 if label_xy is None else label_xy[0]
        y = (p1[1] + p2[1]) / 2 if label_xy is None else label_xy[1]
        _text(ax, x, y, label, size=label_size, color=color,
              bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="none", alpha=0.96),
              zorder=zorder + 1)


def _rect(ax, x, y, w, h, text, fill=BLUE_FILL, edge=BLUE, size=8.4, lw=1.15):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fill,
                           edgecolor=edge, linewidth=lw, zorder=3))
    _text(ax, x, y, text, size=size, zorder=4)


def _rounded(ax, x, y, w, h, text, fill=TEAL_FILL, edge=TEAL, size=9, lw=1.2):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={h/2:.2f}",
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=3,
    ))
    _text(ax, x, y, text, size=size, zorder=4)


def _diamond(ax, x, y, w, h, text, fill=AMBER_FILL, edge=AMBER, size=8.2):
    pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge,
                         linewidth=1.15, zorder=3))
    _text(ax, x, y, text, size=size, zorder=4)


def _io(ax, x, y, w, h, text, fill=ORANGE_FILL, edge=ORANGE, size=8.4, skew=1.4):
    pts = [(x - w / 2 + skew, y + h / 2), (x + w / 2, y + h / 2),
           (x + w / 2 - skew, y - h / 2), (x - w / 2, y - h / 2)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge,
                         linewidth=1.15, zorder=3))
    _text(ax, x, y, text, size=size, zorder=4)


def _connector(ax, x, y, label, r=1.2):
    ax.add_patch(Circle((x, y), r, facecolor=GRAY_FILL, edgecolor=GRAY,
                        linewidth=1.05, zorder=4))
    _text(ax, x, y - 0.05, label, size=7.6, color=GRAY, bold=True, zorder=5)


# --------------------------------------------------------------------------
# 1. Flowchart
# --------------------------------------------------------------------------
def draw_flowchart(outdir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(16, 10.6))
    fig.patch.set_facecolor(WHITE)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-5.2, 68.4)
    ax.axis("off")

    _text(ax, 2, 66.6, "图 1  系统总体流程图", size=15.5, color=NAVY,
          bold=True, ha="left")
    _text(ax, 2, 64.1,
          "基于模拟车辆遥测数据的无线传感网络驾驶行为监测与分级告警系统",
          size=9.6, color=MUTED, ha="left")
    _text(ax, 100, 66.2, "符号：ISO 5807 / ANSI", size=7.6, color=MUTED,
          ha="right")

    panels = [
        (3.0, 1.0, 30.5, 59.0, "#F7FAFC", "#CBD5E0",
         "①  数据准备与模型训练", NAVY),
        (35.5, 1.0, 29.0, 59.0, "#F5FBF9", "#C8E3DD",
         "②  WSN 仿真与在线预测", TEAL),
        (68.0, 1.0, 29.0, 59.0, "#FCF8F5", "#E8D3C6",
         "③  风险告警、展示与实验", ORANGE),
    ]
    for x, y, w, h, fc, ec, title, tc in panels:
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor=fc, edgecolor=ec, linewidth=0.9,
                                    zorder=0))
        _text(ax, x + w / 2, y + h - 2.4, title, size=10.0, color=tc,
              bold=True, zorder=1)

    # ----- column 1 -------------------------------------------------------
    c1 = 17.5
    _rounded(ax, c1, 53.2, 12.5, 4.4, "开始")
    _io(ax, c1, 46.4, 24.5, 5.0, "读取 / 上传车辆遥测 CSV")
    _rect(ax, c1, 39.2, 26.5, 5.4,
          "字段、类型、缺失、重复、标签校验", fill=BLUE_FILL, edge=BLUE)
    _diamond(ax, c1, 31.0, 13.5, 7.0, "数据校验\n通过？")
    _rounded(ax, 27.0, 31.0, 5.8, 4.6, "报错\n终止", fill="#FCE8E6",
             edge="#B42318", size=6.9)
    _rect(ax, c1, 22.6, 24.5, 5.2, "分层划分 70% / 15% / 15%\n随机种子固定",
          fill=BLUE_FILL, edge=BLUE)
    _rect(ax, c1, 15.2, 25.5, 5.5,
          "LightGBM 训练\n训练集拟合，验证集早停", fill=BLUE_FILL, edge=BLUE)
    _rect(ax, c1, 7.6, 26.0, 6.0,
          "验证集评估 + 阈值校准\n保存模型与阈值", fill=BLUE_FILL, edge=BLUE)
    _connector(ax, c1, 2.2, "A")

    # arrows, column 1
    _arrow(ax, (c1, 51.0), (c1, 48.9))
    _arrow(ax, (c1, 43.9), (c1, 41.9))
    _arrow(ax, (c1, 36.5), (c1, 34.5))
    _arrow(ax, (c1, 27.5), (c1, 25.2), label="是", label_xy=(c1 + 1.25, 26.2))
    _arrow(ax, (c1, 20.0), (c1, 17.95))
    _arrow(ax, (c1, 12.45), (c1, 10.6))
    _arrow(ax, (c1, 4.6), (c1, 3.4))
    _arrow(ax, (24.25, 31.0), (27.0, 31.0), label="否",
           label_xy=(25.35, 32.8), label_size=7.4)

    # ----- column 2 -------------------------------------------------------
    c2 = 50.0
    _connector(ax, c2, 53.4, "A")
    _rect(ax, c2, 46.8, 26.0, 5.6,
          "四节点 WSN 逻辑仿真\n丢包率 / 时延 / 随机种子", fill=TEAL_FILL, edge=TEAL)
    _rect(ax, c2, 38.8, 26.0, 5.6,
          "网关汇聚四节点数据\n丢包特征保留 NaN", fill=TEAL_FILL, edge=TEAL)
    _rect(ax, c2, 30.8, 26.0, 5.6,
          "LightGBM 三分类预测\n输出三类概率", fill=TEAL_FILL, edge=TEAL)
    _rect(ax, c2, 22.8, 26.0, 5.6,
          "风险评分\nR = P(Agg) + P(Dis)", fill=ORANGE_FILL, edge=ORANGE)
    _rect(ax, c2, 14.8, 26.0, 5.6,
          "三级阈值映射\nτ1 / τ2 / τ3（验证集校准）", fill=TEAL_FILL, edge=TEAL)
    _rect(ax, c2, 7.8, 27.0, 5.8,
          "规则引擎 + 等级合并\n取模型等级与规则等级最大值",
          fill=PURPLE_FILL, edge=PURPLE)
    _connector(ax, c2, 2.2, "B")

    _arrow(ax, (c2, 52.2), (c2, 49.6))
    _arrow(ax, (c2, 44.0), (c2, 41.6))
    _arrow(ax, (c2, 36.0), (c2, 33.6))
    _arrow(ax, (c2, 28.0), (c2, 25.6))
    _arrow(ax, (c2, 20.0), (c2, 17.6))
    _arrow(ax, (c2, 12.0), (c2, 10.7))
    _arrow(ax, (c2, 4.9), (c2, 3.4))

    # ----- column 3 -------------------------------------------------------
    c3 = 82.0
    _connector(ax, c3, 53.4, "B")
    _rect(ax, c3, 46.6, 26.0, 6.0,
          "Streamlit 六页界面\n概览 / 数据 / 训练 / 仿真 / 监测 / 实验",
          fill=PURPLE_FILL, edge=PURPLE)
    _rect(ax, c3, 37.6, 26.0, 6.0,
          "实验一 / 二 / 三\n分类、丢包鲁棒性、缺失告警", fill=PURPLE_FILL, edge=PURPLE)
    _rect(ax, c3, 28.6, 26.0, 6.0,
          "生成 CSV / JSON / 图表 / 报告", fill=ORANGE_FILL, edge=ORANGE)
    _rect(ax, c3, 19.6, 26.0, 6.0,
          "告警日志查看、筛选、导出", fill=ORANGE_FILL, edge=ORANGE)
    _rounded(ax, c3, 10.8, 12.5, 4.6, "结束")

    _arrow(ax, (c3, 52.15), (c3, 49.6))
    _arrow(ax, (c3, 43.6), (c3, 40.6))
    _arrow(ax, (c3, 34.6), (c3, 31.6))
    _arrow(ax, (c3, 25.6), (c3, 22.6))
    _arrow(ax, (c3, 16.6), (c3, 13.1))

    # legend
    ly = -1.35
    _text(ax, 2.0, ly, "图例：", size=7.8, color=MUTED, ha="left")
    ax.add_patch(Ellipse((10.0, ly), 2.6, 1.25, facecolor=TEAL_FILL,
                         edgecolor=TEAL, lw=0.9))
    _text(ax, 11.9, ly, "开始/结束", size=7.4, color=MUTED, ha="left")
    ax.add_patch(Rectangle((23.5, ly - 0.62), 2.6, 1.25, facecolor=BLUE_FILL,
                           edgecolor=BLUE, lw=0.9))
    _text(ax, 25.5, ly, "处理", size=7.4, color=MUTED, ha="left")
    ax.add_patch(Polygon([(39.0, ly + 0.8), (40.5, ly), (39.0, ly - 0.8),
                          (37.5, ly)], closed=True, facecolor=AMBER_FILL,
                         edgecolor=AMBER, lw=0.9))
    _text(ax, 41.2, ly, "判断", size=7.4, color=MUTED, ha="left")
    ax.add_patch(Polygon([(54.0, ly + 0.62), (56.6, ly + 0.62),
                          (56.2, ly - 0.62), (51.6, ly - 0.62)], closed=True,
                         facecolor=ORANGE_FILL, edgecolor=ORANGE, lw=0.9))
    _text(ax, 57.4, ly, "输入/输出", size=7.4, color=MUTED, ha="left")
    ax.add_patch(Circle((70.0, ly), 0.75, facecolor=GRAY_FILL,
                        edgecolor=GRAY, lw=0.9))
    _text(ax, 71.2, ly, "页内连接符", size=7.4, color=MUTED, ha="left")

    _text(ax, 2.0, -3.8,
          "注：WSN 为基于表格数据的 Python 逻辑仿真，不是真实无线硬件或网络协议测试；"
          "风险评分只表示模型对风险行为类别的预测倾向，不代表事故概率。",
          size=7.0, color=MUTED, ha="left")

    paths = _save(fig, outdir, "01_系统总体流程图")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------
# 2. UML 2.5 sequence diagram
# --------------------------------------------------------------------------
def _uml_frame(ax, x, y, w, h, label):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=PURPLE,
                           linewidth=1.0, linestyle=(0, (4, 3)), zorder=1.2))
    tw = min(w * 0.62, max(8.0, 0.62 * len(label) + 2.8))
    pts = [(x, y), (x + tw, y), (x + tw, y - 2.15), (x + 1.9, y - 2.15),
           (x, y - 1.15)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=WHITE, edgecolor=PURPLE,
                         linewidth=1.0, zorder=3))
    _text(ax, x + 0.8, y - 1.02, label, size=6.7, color=PURPLE, ha="left",
          bold=True, zorder=4)


def _note(ax, x, y, w, h, text):
    fold = 1.1
    pts = [(x, y), (x + w - fold, y), (x + w, y - fold),
           (x + w, y - h), (x, y - h)]
    ax.add_patch(Polygon(pts, closed=True, facecolor="#FFFBEA",
                         edgecolor="#B7791F", linewidth=0.9, zorder=3))
    ax.add_patch(Polygon([(x + w - fold, y), (x + w - fold, y - fold),
                          (x + w, y - fold)], closed=True,
                         facecolor="#F6E7B8", edgecolor="#B7791F",
                         linewidth=0.7, zorder=4))
    _text(ax, x + w / 2, y - h / 2 - 0.15, text, size=6.4, color="#6B4E00",
          zorder=5)


def _msg(ax, x1, x2, y, text, ret=False, fs=6.7):
    start = x1 + 0.55 if x2 > x1 else x1 - 0.55
    end = x2 - 0.55 if x2 > x1 else x2 + 0.55
    style = (0, (3, 2.2)) if ret else "-"
    head = "->" if ret else "-|>"
    ax.add_patch(FancyArrowPatch(
        (start, y), (end, y), arrowstyle=head, mutation_scale=9.5,
        linewidth=0.95, color=ARROW, linestyle=style, shrinkA=0, shrinkB=0,
        zorder=6,
    ))
    ax.text((start + end) / 2, y + 0.82, text, fontsize=fs, color=INK,
            ha="center", va="bottom", fontproperties=FONT, zorder=7,
            bbox=dict(boxstyle="round,pad=0.12", fc=WHITE, ec="none", alpha=0.94))


def _self_msg(ax, x, y, text, fs=6.3):
    x0, x1 = x + 0.5, x + 4.7
    ax.plot([x0, x1, x1, x0], [y, y, y - 1.85, y - 1.85],
            color=ARROW, linewidth=0.95, zorder=6, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(
        (x0 + 0.65, y - 1.85), (x0, y - 1.85), arrowstyle="-|>",
        mutation_scale=9.0, linewidth=0.95, color=ARROW, shrinkA=0,
        shrinkB=0, zorder=7,
    ))
    ax.text(x1 + 0.35, y - 0.92, text, fontsize=fs, color=INK, ha="left",
            va="center", fontproperties=FONT, zorder=7,
            bbox=dict(boxstyle="round,pad=0.10", fc=WHITE, ec="none", alpha=0.94))


def draw_sequence(outdir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(16, 11.3))
    fig.patch.set_facecolor(WHITE)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-5.0, 100.5)
    ax.axis("off")

    _text(ax, 2, 99.0, "图 2  驾驶行为监测与三级告警时序图", size=15.5,
          color=NAVY, bold=True, ha="left")
    _text(ax, 2, 96.4,
          "UML 2.5 时序图 · 场景：样本选择 → WSN 丢包仿真 → LightGBM 预测 → 风险评分与三级告警 → 日志导出",
          size=8.8, color=MUTED, ha="left")
    _text(ax, 100, 99.0, "UML 2.5", size=8.0, color=MUTED, ha="right")

    participants = [
        (24, "«boundary»", "监测页面", "MonitorPage", BLUE_FILL, BLUE),
        (42, "«service»", "WSN 仿真器", "WSSimulator", TEAL_FILL, TEAL),
        (60, "«service»", "模型服务", "ModelService", TEAL_FILL, TEAL),
        (77, "«service»", "告警引擎", "AlertService", ORANGE_FILL, ORANGE),
        (93, "«entity»", "告警日志", "AlertLog", PURPLE_FILL, PURPLE),
    ]
    # actor
    ax.add_patch(Circle((7, 94.15), 0.52, facecolor=WHITE, edgecolor=INK,
                        linewidth=0.9, zorder=3))
    ax.plot([7, 7], [93.63, 92.55], color=INK, lw=0.9, zorder=3)
    ax.plot([6.35, 7.65], [93.27, 93.27], color=INK, lw=0.9, zorder=3)
    ax.plot([6.45, 7, 7.55], [92.0, 92.55, 92.0], color=INK, lw=0.9, zorder=3)
    _text(ax, 7, 91.15, "用户", size=8.2, bold=True)

    for x, stereo, name, cls, fc, ec in participants:
        ax.add_patch(Rectangle((x - 6.5, 89.0), 13.0, 5.5, facecolor=fc,
                               edgecolor=ec, linewidth=1.0, zorder=3))
        _text(ax, x, 93.65, stereo, size=6.1, color=MUTED, zorder=4)
        _text(ax, x, 91.85, name, size=8.1, bold=True, zorder=4)
        _text(ax, x, 90.2, cls, size=6.8, color=MUTED, zorder=4)

    for x, *_ in participants:
        ax.plot([x, x], [89.0, 4.0], color="#A7B1BC", lw=0.75,
                linestyle=(0, (2.6, 2.6)), zorder=1)
    ax.plot([7, 7], [90.5, 4.0], color="#A7B1BC", lw=0.75,
            linestyle=(0, (2.6, 2.6)), zorder=1)

    # activation bars
    for x, top, bottom in ((24, 84.2, 7.4), (42, 73.2, 60.0),
                           (60, 80.4, 47.8), (77, 44.2, 27.5),
                           (93, 20.4, 7.4)):
        ax.add_patch(Rectangle((x - 0.45, bottom), 0.9, top - bottom,
                               facecolor="#DCE6F1", edgecolor=BLUE,
                               linewidth=0.65, zorder=2))

    # frames first (behind messages)
    _uml_frame(ax, 35.0, 70.7, 19.5, 8.8, "loop [N1…N4]")
    _uml_frame(ax, 20.0, 22.4, 78.5, 16.2, "opt [用户确认写入/导出]")

    # 1–4
    _msg(ax, 7, 24, 84.0, "1  选择样本 / 输入 10 项特征")
    _msg(ax, 24, 60, 80.0, "2  加载模型与校准阈值")
    _msg(ax, 60, 24, 77.0, "3  模型就绪", ret=True)
    _msg(ax, 24, 42, 73.0, "4  simulate(sample, loss, delay, seed)")

    # loop body
    _self_msg(ax, 42, 68.0, "5  封装数据包并发送")
    _self_msg(ax, 42, 64.0, "6  丢包丢弃；时延随机")
    _msg(ax, 42, 24, 60.0, "7  merged 特征 + PDR/时延/完整率", ret=True)

    # model branch
    _msg(ax, 24, 60, 56.0, "8  predict_proba(features)")
    _self_msg(ax, 60, 52.0, "9  NaN 原生缺失推理")
    _msg(ax, 60, 24, 48.0, "10  p_Safe, p_Agg, p_Dis, R", ret=True)

    # alert branch
    _msg(ax, 24, 77, 44.0, "11  assess(record, probabilities, thresholds)")
    _self_msg(ax, 77, 40.0, "12  τ1/τ2/τ3 映射等级")
    _self_msg(ax, 77, 36.0, "13  规则引擎校验")
    _self_msg(ax, 77, 32.0, "14  level = max(...)")
    _msg(ax, 77, 24, 28.0, "15  Assessment(level, reasons, completeness)", ret=True)
    _msg(ax, 24, 7, 24.0, "16  显示概率、风险评分与告警", ret=True)

    # opt fragment
    _msg(ax, 24, 93, 20.0, "17  append(record)")
    _msg(ax, 93, 24, 16.0, "18  写入成功", ret=True)
    _msg(ax, 24, 93, 12.0, "19  export CSV")
    _msg(ax, 93, 7, 8.0, "20  下载告警日志", ret=True)

    # missing-data note
    _note(ax, 63.2, 61.3, 24.0, 4.1,
          "丢包特征不插补，保持 NaN\nLightGBM 原生缺失值处理")
    ax.plot([63.2, 60.45], [58.0, 57.1], color="#B7791F", lw=0.8,
            linestyle=(0, (2.5, 2.0)), zorder=2)

    # legend
    ly = -2.35
    ax.plot([3.0, 7.2], [ly, ly], color=ARROW, lw=1.0)
    ax.add_patch(FancyArrowPatch((6.8, ly), (7.2, ly), arrowstyle="-|>",
                                 mutation_scale=8.5, color=ARROW, lw=1.0))
    _text(ax, 8.0, ly, "同步消息", size=6.8, color=MUTED, ha="left")
    ax.plot([18.0, 22.2], [ly, ly], color=ARROW, lw=1.0,
            linestyle=(0, (3, 2.2)))
    ax.add_patch(FancyArrowPatch((21.8, ly), (22.2, ly), arrowstyle="->",
                                 mutation_scale=8.5, color=ARROW, lw=1.0))
    _text(ax, 23.0, ly, "返回消息", size=6.8, color=MUTED, ha="left")
    ax.add_patch(Rectangle((33.0, ly - 0.55), 0.9, 1.1, facecolor="#DCE6F1",
                           edgecolor=BLUE, lw=0.7))
    _text(ax, 34.4, ly, "激活期", size=6.8, color=MUTED, ha="left")
    ax.add_patch(Rectangle((44.0, ly - 0.55), 3.2, 1.1, fill=False,
                           edgecolor=PURPLE, lw=0.8, linestyle=(0, (3, 2))))
    _text(ax, 47.8, ly, "组合片段", size=6.8, color=MUTED, ha="left")
    ax.add_patch(Polygon([(61.0, ly + 0.65), (65.0, ly + 0.65),
                          (64.4, ly - 0.55), (60.4, ly - 0.55)], closed=True,
                         fill=False, edgecolor="#B7791F", lw=0.8))
    _text(ax, 66.0, ly, "注释", size=6.8, color=MUTED, ha="left")

    _text(ax, 2, -4.45,
          "说明：WSN 为 Python 表格逻辑仿真，不是真实无线硬件或网络协议；图中消息 5–6 表示丢包/时延逻辑，"
          "缺失特征不做插补，直接交给 LightGBM 原生缺失值处理。",
          size=6.6, color=MUTED, ha="left")

    paths = _save(fig, outdir, "02_系统时序图")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------
# 3. UML 2.5 class diagram
# --------------------------------------------------------------------------
def _class_box(ax, x, y, w, h, name, stereo, attrs, methods, fill, edge):
    top = y + h / 2
    header = 3.3
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=WHITE,
                           edgecolor=edge, linewidth=1.0, zorder=3))
    ax.add_patch(Rectangle((x - w / 2, top - header), w, header,
                           facecolor=fill, edgecolor=edge, linewidth=1.0,
                           zorder=3.1))
    _text(ax, x, top - 0.95, stereo, size=5.8, color=MUTED, zorder=4)
    _text(ax, x, top - 2.3, name, size=8.2, bold=True, zorder=4)

    cursor = top - header - 0.2
    if attrs:
        for i, line in enumerate(attrs):
            _text(ax, x - w / 2 + 0.65, cursor - 0.95 - i * 1.42, line,
                  size=6.25, ha="left", zorder=4)
        cursor -= 0.95 + len(attrs) * 1.42 + 0.1
        ax.plot([x - w / 2, x + w / 2], [cursor, cursor], color=edge,
                lw=0.55, zorder=4)
    if methods:
        start = cursor - 0.95 if attrs else top - header - 0.95
        for i, line in enumerate(methods):
            _text(ax, x - w / 2 + 0.65, start - i * 1.42, line, size=6.25,
                  ha="left", zorder=4)


def _dep_arrow(ax, p, q, label=None, ls=(0, (3, 2.5)), color="#4A5568",
               label_xy=None):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle="->", mutation_scale=8.8, linewidth=0.85,
        color=color, linestyle=ls, shrinkA=0, shrinkB=0, zorder=2.4,
    ))
    if label:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        if label_xy is not None:
            mx, my = label_xy
        _text(ax, mx, my, label, size=5.9, color=color,
              bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec="none",
                        alpha=0.96), zorder=4)


def _uml_diamond(ax, center, direction, filled=True, size=1.0):
    dx, dy = direction
    n = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / n, dy / n
    vx, vy = -uy, ux
    cx, cy = center
    pts = [(cx + ux * size, cy + uy * size),
           (cx + vx * size * 0.52, cy + vy * size * 0.52),
           (cx - ux * size, cy - uy * size),
           (cx - vx * size * 0.52, cy - vy * size * 0.52)]
    ax.add_patch(Polygon(pts, closed=True,
                         facecolor=INK if filled else WHITE, edgecolor=INK,
                         linewidth=0.85, zorder=3.5))


def _composition(ax, p, q, parts="4"):
    dx, dy = q[0] - p[0], q[1] - p[1]
    n = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / n, dy / n
    _uml_diamond(ax, (p[0] + ux * 0.85, p[1] + uy * 0.85), (dx, dy), True, 0.82)
    ax.plot([p[0] + ux * 1.6, q[0]], [p[1] + uy * 1.6, q[1]],
            color=INK, lw=0.9, zorder=2.6)
    _text(ax, p[0] + 1.6, p[1] - 1.6, "1", size=6.2, color=INK,
          bbox=dict(boxstyle="round,pad=0.10", fc=WHITE, ec="none", alpha=0.95))
    _text(ax, q[0] - 1.0, q[1] + 0.9, parts, size=6.2, color=INK)


def draw_class(outdir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(18, 12.4))
    fig.patch.set_facecolor(WHITE)
    ax.set_xlim(-2, 102)
    ax.set_ylim(4.8, 70.2)
    ax.axis("off")

    _text(ax, 2, 68.4, "图 3  系统 UML 类图", size=15.5, color=NAVY,
          bold=True, ha="left")
    _text(ax, 2, 65.9,
          "UML 2.5 类图 · 服务层为模块职责抽象；领域字段对应 src/ 实现",
          size=8.8, color=MUTED, ha="left")
    _text(ax, 100, 68.4, "UML 2.5", size=8.0, color=MUTED, ha="right")

    # layer panels
    ax.add_patch(FancyBboxPatch((2, 43.5), 96, 19.8,
                                boxstyle="round,pad=0,rounding_size=0.7",
                                facecolor="#F7FAFC", edgecolor="#CBD5E0",
                                linewidth=0.9, zorder=0))
    ax.add_patch(FancyBboxPatch((2, 12.5), 96, 27.0,
                                boxstyle="round,pad=0,rounding_size=0.7",
                                facecolor="#F7FCFB", edgecolor="#C8E3DD",
                                linewidth=0.9, zorder=0))
    _text(ax, 4.0, 61.6, "服务层 / Service Layer", size=8.4, color=NAVY,
          bold=True, ha="left")
    _text(ax, 4.0, 37.8, "领域模型层 / Domain Model", size=8.4, color=TEAL,
          bold=True, ha="left")

    # ---- service layer ---------------------------------------------------
    sy, sh, sw = 51.8, 11.8, 14.8
    services = [
        (8.5, "DataService", BLUE_FILL, BLUE,
         ["+ load_dataset(cfg, path)", "+ validate_dataset(df)",
          "+ split_dataset(df, cfg)", "+ dataset_report(df)"]),
        (24.5, "ModelService", TEAL_FILL, TEAL,
         ["+ train_model(train, val)", "+ predict_proba_frame(m, df)",
          "+ evaluate_model(m, df)", "+ save_model() / load_model()"]),
        (40.5, "WSSimulator", TEAL_FILL, TEAL,
         ["+ build_nodes(cfg)", "+ simulate_dataframe(df, …)",
          "+ stats_table(stats)"]),
        (56.5, "AlertService", ORANGE_FILL, ORANGE,
         ["+ calibrate_thresholds(…)", "+ assess_record(row, probs)",
          "+ assess_dataframe(df, pred)"]),
        (72.5, "ExperimentService", PURPLE_FILL, PURPLE,
         ["+ run_experiment_1/2/3()", "+ run_all_experiments()",
          "+ write_manifest()"]),
        (88.5, "Dashboard", PURPLE_FILL, PURPLE,
         ["+ render_overview()", "+ render_monitor()",
          "+ render_experiments()"]),
    ]
    for x, name, fill, edge, methods in services:
        _class_box(ax, x, sy, sw, sh, name, "«service»", [], methods,
                   fill, edge)

    # ---- domain layer ----------------------------------------------------
    dy, dh, dw = 24.0, 15.0, 12.6
    domains = [
        (8.0, "SplitResult", "«dataclass»",
         ["+ train: DataFrame", "+ validation: DataFrame",
          "+ test: DataFrame", "+ seed: int"], []),
        (22.0, "TrainedModel", "«dataclass»",
         ["+ model: LGBMClassifier", "+ features: list[str]",
          "+ classes: list[str]", "+ trained_at: str",
          "+ params: dict", "+ data_summary: dict"], []),
        (36.0, "SensorNode", "«dataclass»",
         ["+ node_id: str", "+ name: str", "+ features: tuple[str, …]"], []),
        (50.0, "WSNResult", "«dataclass»",
         ["+ merged: DataFrame", "+ packet_log: DataFrame",
          "+ stats: dict", "+ config: dict"], []),
        (64.0, "Rule", "«dataclass»",
         ["+ id: str", "+ field: str", "+ operator: str",
          "+ value: float", "+ severity: int", "+ label: str",
          "+ message: str"], []),
        (78.0, "Assessment", "«dataclass»",
         ["+ risk_score: float", "+ model_level: int",
          "+ rule_level: int", "+ level: int", "+ level_label: str",
          "+ reasons: list[str]", "+ feature_completeness"], []),
        (92.0, "AlertLog", "«entity»",
         ["+ path: Path", "+ COLUMNS: list[str]"],
         ["+ append(record)", "+ load() / filter()", "+ export(path)"]),
    ]
    for x, name, stereo, attrs, methods in domains:
        _class_box(ax, x, dy, dw, dh, name, stereo, attrs, methods,
                   GRAY_FILL, GRAY)

    # ---- relationships ---------------------------------------------------
    _dep_arrow(ax, (8.5, 45.9), (8.0, 31.4), "«create» 1",
               label_xy=(10.2, 35.3))
    _dep_arrow(ax, (24.5, 45.9), (22.0, 31.4), "«create» 1",
               label_xy=(23.8, 35.3))
    _composition(ax, (40.5, 45.9), (36.0, 31.4), "4")
    _dep_arrow(ax, (40.5, 45.9), (50.0, 31.4), "«create» 1",
               label_xy=(47.2, 37.0))
    _dep_arrow(ax, (56.5, 45.9), (64.0, 31.4), "0..*",
               label_xy=(60.5, 37.0))
    _dep_arrow(ax, (56.5, 45.9), (78.0, 31.4), "«create» 0..*",
               label_xy=(68.5, 37.3))
    _dep_arrow(ax, (88.5, 45.9), (92.0, 31.4), "读取/导出",
               label_xy=(90.8, 37.0))

    # AlertLog aggregates Assessment records: route below the domain boxes
    ax.plot([84.6, 84.6], [16.5, 14.2], color=INK, lw=0.9, zorder=2.6)
    ax.plot([84.6, 92.0], [14.2, 14.2], color=INK, lw=0.9, zorder=2.6)
    ax.plot([92.0, 92.0], [14.2, 15.55], color=INK, lw=0.9, zorder=2.6)
    _uml_diamond(ax, (92.0, 16.5), (0, 1), False, 1.0)
    _text(ax, 86.8, 13.0, "记录 0..*", size=6.1, color=INK,
          bbox=dict(boxstyle="round,pad=0.12", fc=WHITE, ec="none", alpha=0.95))

    # legend / notes
    ly = 9.0
    _text(ax, 2.0, ly, "图例：", size=6.8, color=MUTED, ha="left")
    _text(ax, 9.0, ly, "+ 公共成员", size=6.6, color=MUTED, ha="left")
    _text(ax, 21.0, ly, "- 私有成员", size=6.6, color=MUTED, ha="left")
    _text(ax, 33.0, ly, "*-- 组合（1 : 4）", size=6.6, color=MUTED, ha="left")
    _text(ax, 51.0, ly, "o-- 聚合（记录 0..*）", size=6.6, color=MUTED, ha="left")
    _text(ax, 70.0, ly, "..> 依赖 / «create»", size=6.6, color=MUTED, ha="left")

    _text(ax, 2.0, 6.3,
          "实现说明：Python 代码以模块函数 + dataclass 组织；图中把模块职责抽象为服务类，"
          "字段与方法对应 src/data.py、src/model.py、src/wsn.py、src/alerts.py、src/experiments.py 与 ui/ 页面。",
          size=6.4, color=MUTED, ha="left")

    paths = _save(fig, outdir, "03_系统UML类图")
    plt.close(fig)
    return paths


def _save(fig, outdir: Path, stem: str) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kwargs in (
        ("png", dict(dpi=300, facecolor=WHITE)),
        ("svg", dict(facecolor=WHITE)),
        ("pdf", dict(facecolor=WHITE)),
    ):
        p = outdir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.12, **kwargs)
        paths.append(p)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=r"E:\大四上\无线传感")
    parser.add_argument("--only", choices=("flow", "sequence", "class", "all"),
                        default="all")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    produced: list[Path] = []
    if args.only in ("flow", "all"):
        produced += draw_flowchart(outdir)
    if args.only in ("sequence", "all"):
        produced += draw_sequence(outdir)
    if args.only in ("class", "all"):
        produced += draw_class(outdir)
    print("生成完成：")
    for p in produced:
        print(" ", p)


if __name__ == "__main__":
    main()
