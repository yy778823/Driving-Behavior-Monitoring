"""绘制系统设计图：UML 用例图、驾驶行为监测核心流程图、UML 时序图、UML 类图。

统一约束：
- 画布 16:9（160 × 90 坐标，输出 4800 × 2700 px / 300 dpi）；
- 纯白背景、低饱和度配色、微软雅黑、扁平化二维图形；
- 标题左对齐，说明文字灰色，图例与注释放置底部；
- 仅使用项目实际实现的功能，不虚构角色、页面或实验指标。

运行：
    py -3.12 scripts/draw_system_diagrams.py --only all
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

# ---------------------------------------------------------------------------
# 统一视觉规范
# ---------------------------------------------------------------------------
NAVY = "#1F3864"
INK = "#17233D"
BLUE = "#2E5C8A"
BLUE_FILL = "#EAF2FB"
TEAL = "#0F6B63"
TEAL_FILL = "#E6F4F1"
ORANGE = "#B45309"
ORANGE_FILL = "#FDF0E2"
PURPLE = "#6B4C9A"
PURPLE_FILL = "#F1ECF9"
GRAY = "#4A5568"
MUTED = "#667085"
LINE = "#CBD5E0"
WHITE = "#FFFFFF"
AMBER = "#B7791F"
AMBER_FILL = "#FFF8E1"

FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD_PATH = Path(r"C:\Windows\Fonts\msyhbd.ttc")
FONT = FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else FontProperties()
FONT_B = (
    FontProperties(fname=str(FONT_BOLD_PATH))
    if FONT_BOLD_PATH.exists()
    else FontProperties(weight="bold")
)


def _text(
    ax,
    x,
    y,
    s,
    size=8.0,
    color=INK,
    bold=False,
    ha="center",
    va="center",
    zorder=6,
    bbox=None,
    linespacing=1.25,
):
    return ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        ha=ha,
        va=va,
        fontproperties=FONT_B if bold else FONT,
        zorder=zorder,
        bbox=bbox,
        linespacing=linespacing,
        clip_on=False,
    )


def _arrow(
    ax,
    p,
    q,
    label=None,
    label_xy=None,
    color=GRAY,
    lw=1.0,
    ls="-",
    rad=0.0,
    label_size=6.4,
    zorder=4,
    shrinkA=0,
    shrinkB=0,
):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="->" if ls != "-" else "-|>",
            mutation_scale=9.5,
            linewidth=lw,
            color=color,
            linestyle=ls,
            shrinkA=shrinkA,
            shrinkB=shrinkB,
            connectionstyle=f"arc3,rad={rad}",
            zorder=zorder,
        )
    )
    if label:
        mx, my = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        if label_xy is not None:
            mx, my = label_xy
        _text(ax, mx, my, label, size=label_size, color=color, zorder=zorder + 1,
              bbox=dict(boxstyle="round,pad=0.10", fc=WHITE, ec="none", alpha=0.93))


def _path_arrow(ax, pts, label=None, label_xy=None, color=GRAY, lw=1.0, ls="-",
                label_size=6.4):
    for i in range(len(pts) - 2):
        ax.plot(
            [pts[i][0], pts[i + 1][0]],
            [pts[i][1], pts[i + 1][1]],
            color=color,
            lw=lw,
            linestyle=ls,
            zorder=3,
        )
    _arrow(ax, pts[-2], pts[-1], label=label, label_xy=label_xy, color=color,
           lw=lw, ls=ls, label_size=label_size)


def _rect(ax, x, y, w, h, text, fc=WHITE, ec=BLUE, size=7.2, bold=False,
          dashed=False, lw=1.0):
    ls = (0, (3, 2)) if dashed else "-"
    ax.add_patch(
        Rectangle(
            (x - w / 2, y - h / 2),
            w,
            h,
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=2,
        )
    )
    _text(ax, x, y, text, size=size, bold=bold, linespacing=1.22)


def _rounded(ax, x, y, w, h, text, fc=WHITE, ec=TEAL, size=8.0, bold=False):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.9",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.05,
            zorder=2,
        )
    )
    _text(ax, x, y, text, size=size, bold=bold)


def _capsule(ax, x, y, w, h, text, fc=WHITE, ec=TEAL, size=7.8, bold=False):
    """流程图起止符：圆角半径为高度一半的胶囊形。"""
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={h / 2:.3f}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.05,
            zorder=2,
        )
    )
    _text(ax, x, y, text, size=size, bold=bold)


def _oval(ax, x, y, w, h, text, fc=WHITE, ec=TEAL, size=7.8, bold=False):
    ax.add_patch(
        Ellipse((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=2)
    )
    _text(ax, x, y, text, size=size, bold=bold)


def _diamond(ax, x, y, w, h, text, fc=WHITE, ec=AMBER, size=7.0):
    pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec,
                         linewidth=1.05, zorder=2))
    _text(ax, x, y, text, size=size, linespacing=1.15)


def _io(ax, x, y, w, h, text, fc=WHITE, ec=BLUE, size=7.0, dashed=False):
    ls = (0, (3, 2)) if dashed else "-"
    pts = [
        (x - w / 2 + 1.2, y + h / 2),
        (x + w / 2, y + h / 2),
        (x + w / 2 - 1.2, y - h / 2),
        (x - w / 2, y - h / 2),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec,
                         linewidth=1.0, linestyle=ls, zorder=2))
    _text(ax, x, y, text, size=size, linespacing=1.18)


def _band(ax, x, y, w, h, fc, ec):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.8",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.8,
            zorder=0,
        )
    )


def _header(ax, title, subtitle, tag):
    _text(ax, 6, 86.2, title, size=17.0, color=NAVY, bold=True, ha="left")
    _text(ax, 6, 82.6, subtitle, size=9.0, color=MUTED, ha="left")
    _text(ax, 154, 86.4, tag, size=8.0, color=MUTED, ha="right")


def _footer(ax, text):
    _text(ax, 6, 1.6, text, size=6.0, color=MUTED, ha="left")


def _save(fig, outdir: Path, stem: str) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kwargs in (
        ("png", dict(dpi=300, facecolor=WHITE)),
        ("svg", dict(facecolor=WHITE)),
        ("pdf", dict(facecolor=WHITE)),
    ):
        p = outdir / f"{stem}.{ext}"
        fig.savefig(p, **kwargs)
        paths.append(p)
    return paths


def _new_axes():
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor(WHITE)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------------------
# 1. UML 2.5 用例图
# ---------------------------------------------------------------------------
def _actor(ax, x, y, label="用户"):
    ax.add_patch(Circle((x, y + 3.2), 2.1, facecolor=WHITE, edgecolor=GRAY,
                        linewidth=1.1, zorder=3))
    ax.plot([x, x], [y + 1.1, y - 4.0], color=GRAY, lw=1.1, zorder=3)
    ax.plot([x - 3.3, x + 3.3], [y - 1.2, y - 1.2], color=GRAY, lw=1.1, zorder=3)
    ax.plot([x, x - 2.6], [y - 4.0, y - 7.2], color=GRAY, lw=1.1, zorder=3)
    ax.plot([x, x + 2.6], [y - 4.0, y - 7.2], color=GRAY, lw=1.1, zorder=3)
    _text(ax, x, y - 9.2, label, size=8.0, color=INK, bold=True)


def draw_usecase(outdir: Path) -> list[Path]:
    fig, ax = _new_axes()
    _header(
        ax,
        "图 1  系统 UML 用例图",
        "UML 2.5 用例图 · 按系统实际六页功能归纳 · 单用户工作台",
        "UML 2.5",
    )

    # 系统边界
    ax.add_patch(
        FancyBboxPatch(
            (30, 8),
            120,
            70,
            boxstyle="round,pad=0,rounding_size=1.0",
            facecolor="#FBFCFE",
            edgecolor=BLUE,
            linewidth=1.1,
            zorder=0,
        )
    )
    _text(ax, 34, 74.5, "驾驶行为监测与分级告警系统", size=9.0, color=NAVY,
          bold=True, ha="left")

    _actor(ax, 14, 45.0, "用户")

    # 左侧：直接由用户发起的用例
    left = [
        (68, "查看系统概览", BLUE, BLUE_FILL),
        (59, "管理数据源", BLUE, BLUE_FILL),
        (50, "数据分析", BLUE, BLUE_FILL),
        (41, "训练与评估模型", TEAL, TEAL_FILL),
        (32, "网络仿真", TEAL, TEAL_FILL),
        (23, "驾驶行为监测", ORANGE, ORANGE_FILL),
        (14, "实验评估", PURPLE, PURPLE_FILL),
    ]
    for yy, name, ec, fc in left:
        _oval(ax, 62, yy, 30, 7.0, name, fc=fc, ec=ec, size=7.6)
        _arrow(ax, (18.5, 44.0), (47.0, yy), color=GRAY, lw=0.85)

    # 右侧：包含/扩展用例
    right = [
        (41, "查看模型指标", TEAL, TEAL_FILL),
        (32, "查看通信统计", TEAL, TEAL_FILL),
        (23, "告警日志管理", ORANGE, ORANGE_FILL),
        (14, "查看 / 导出实验结果", PURPLE, PURPLE_FILL),
    ]
    for yy, name, ec, fc in right:
        _oval(ax, 120, yy, 30, 7.0, name, fc=fc, ec=ec, size=7.4)

    # 扩展：管理数据源 -> 数据分析（可选上传/恢复默认）
    _path_arrow(ax, [(77.0, 59.0), (82.0, 59.0), (82.0, 50.0), (77.0, 50.0)],
                color=GRAY, ls=(0, (3, 2)), lw=0.9)
    _text(ax, 83.5, 55.2, "«扩展»", size=6.4, color=GRAY, ha="left")
    _text(ax, 83.5, 53.0, "上传 / 恢复默认", size=5.5, color=MUTED, ha="left")

    # 包含：训练 -> 查看模型指标
    _arrow(ax, (77, 41), (105, 41), label="«包含»", label_xy=(91, 42.3),
           color=GRAY, ls=(0, (3, 2)), lw=0.9, label_size=6.4)

    # 包含：网络仿真 -> 查看通信统计
    _arrow(ax, (77, 32), (105, 32), label="«包含»", label_xy=(91, 33.3),
           color=GRAY, ls=(0, (3, 2)), lw=0.9, label_size=6.4)

    # 扩展：告警日志管理 -> 驾驶行为监测（可选写入/筛选/导出）
    _arrow(ax, (105, 23), (77, 23), label="«扩展»", label_xy=(91, 24.3),
           color=GRAY, ls=(0, (3, 2)), lw=0.9, label_size=6.4)

    # 包含：实验评估 -> 查看/导出实验结果
    _arrow(ax, (77, 14), (105, 14), label="«包含»", label_xy=(91, 15.3),
           color=GRAY, ls=(0, (3, 2)), lw=0.9, label_size=6.4)

    # 图例
    ly = 5.2
    _text(ax, 6, ly, "图例：", size=6.6, color=MUTED, ha="left")
    ax.add_patch(Circle((17.0, ly + 0.9), 0.6, facecolor=WHITE, edgecolor=GRAY,
                        linewidth=0.7, zorder=4))
    ax.plot([17.0, 17.0], [ly + 0.3, ly - 0.7], color=GRAY, lw=0.7, zorder=4)
    ax.plot([15.6, 18.4], [ly - 0.1, ly - 0.1], color=GRAY, lw=0.7, zorder=4)
    ax.plot([17.0, 16.2], [ly - 0.7, ly - 1.5], color=GRAY, lw=0.7, zorder=4)
    ax.plot([17.0, 17.8], [ly - 0.7, ly - 1.5], color=GRAY, lw=0.7, zorder=4)
    _text(ax, 24, ly, "参与者", size=6.3, color=MUTED, ha="left")
    ax.plot([31, 39], [ly, ly], color=GRAY, lw=0.9)
    _text(ax, 41, ly, "关联", size=6.3, color=MUTED, ha="left")
    _arrow(ax, (50, ly), (58, ly), color=GRAY, ls=(0, (3, 2)), lw=0.8)
    _text(ax, 60, ly, "«包含»", size=6.3, color=MUTED, ha="left")
    _arrow(ax, (76, ly), (84, ly), color=GRAY, ls=(0, (3, 2)), lw=0.8)
    _text(ax, 86, ly, "«扩展»", size=6.3, color=MUTED, ha="left")
    _text(ax, 104, ly, "矩形 = 系统边界；椭圆 = 用例", size=6.3, color=MUTED,
          ha="left")

    _footer(
        ax,
        "说明：系统为单用户 Streamlit 工作台，无登录、角色权限或管理员功能；"
        "“管理数据源”对应侧栏上传 CSV 与恢复默认数据集，是数据分析的可选扩展。",
    )
    paths = _save(fig, outdir, "01_系统UML用例图")
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# 2. 用户使用流程图（面向最终用户，不展开内部实现）
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 2b. 驾驶行为监测核心流程图（仅中心主链路）
# ---------------------------------------------------------------------------
def draw_coreflow(outdir: Path) -> list[Path]:
    """仅表达驾驶行为监测主链，不把数据分析/训练/实验画入主流程。"""
    fig, ax = _new_axes()
    _header(
        ax,
        "图 2  驾驶行为监测与三级告警核心流程图",
        "ISO 5807 记法 · 仅表达监测主链：样本输入 → LightGBM 预测 → 风险评分 → 三级告警 → 日志",
        "ISO 5807 / ANSI",
    )

    # 主链：加载 -> 输入 -> 可选丢包仿真 -> 预测 -> 风险 -> 阈值/规则 -> 判断
    _capsule(ax, 80, 79.0, 16, 4.8, "开始", fc=TEAL_FILL, ec=TEAL, size=7.4)
    _rect(ax, 80, 72.8, 54, 5.8, "系统：加载模型、告警阈值与测试数据",
          fc=BLUE_FILL, ec=BLUE, size=6.8)
    _arrow(ax, (80, 76.6), (80, 75.7))

    _rect(ax, 80, 66.3, 62, 6.0, "用户：选择测试样本 / 手动输入 10 项特征",
          fc=PURPLE_FILL, ec=PURPLE, size=6.7)
    _arrow(ax, (80, 69.9), (80, 69.3))

    _rect(ax, 80, 59.6, 60, 6.4,
          "可选：模拟 WSN 丢包 / 节点故障\n（缺失特征保留 NaN，交由模型处理）",
          fc=AMBER_FILL, ec=AMBER, size=6.2, dashed=True)
    _arrow(ax, (80, 63.3), (80, 62.8))

    _rect(ax, 80, 51.6, 62, 6.6,
          "系统：LightGBM 三分类预测\n输出 Safe / Aggressive / Distracted 概率",
          fc=TEAL_FILL, ec=TEAL, size=6.7)
    _arrow(ax, (80, 56.4), (80, 54.9))

    _rect(ax, 80, 43.8, 62, 6.6,
          "系统：计算风险评分\nR = P(Aggressive) + P(Distracted)",
          fc=ORANGE_FILL, ec=ORANGE, size=6.8)
    _arrow(ax, (80, 48.3), (80, 47.1))

    _rect(ax, 80, 36.0, 64, 7.0,
          "系统：三级阈值映射 + 规则引擎\n取模型等级与规则等级最大值",
          fc=TEAL_FILL, ec=TEAL, size=6.7)
    _arrow(ax, (80, 40.5), (80, 39.5))

    _diamond(ax, 80, 26.8, 28, 8.5, "是否触发告警？",
             fc=AMBER_FILL, ec=AMBER, size=7.0)
    _arrow(ax, (80, 32.5), (80, 31.05))

    # 否：正常显示；是：显示告警并写日志
    _path_arrow(ax, [(66, 26.8), (30, 26.8), (30, 20.4)])
    _path_arrow(ax, [(94, 26.8), (130, 26.8), (130, 20.4)])
    _text(ax, 47.5, 28.0, "否", size=7.2, color=MUTED)
    _text(ax, 112.5, 28.0, "是", size=7.2, color=ORANGE)

    _rect(ax, 30, 17.2, 38, 6.4,
          "系统：显示正常状态（L0）、\n数据完整度",
          fc=BLUE_FILL, ec=BLUE, size=6.6)
    _rect(ax, 130, 17.2, 40, 6.4,
          "系统：显示告警等级（L1–L3）、\n概率与触发原因",
          fc=ORANGE_FILL, ec=ORANGE, size=6.5)

    _arrow(ax, (130, 14.0), (130, 12.2))
    _io(ax, 130, 9.8, 42, 4.8, "用户：确认写入 / 导出告警日志",
        fc=PURPLE_FILL, ec=PURPLE, size=6.4, dashed=True)

    # 两侧汇入居中的结束符
    _path_arrow(ax, [(30, 14.0), (30, 6.3), (71, 6.3)])
    _path_arrow(ax, [(130, 7.4), (130, 6.3), (89, 6.3)])
    _capsule(ax, 80, 4.7, 18, 4.2, "结束 / 退出系统",
             fc=TEAL_FILL, ec=TEAL, size=6.8)

    # 图例（底部单行，避开结束符、汇合线与页脚）
    _text(ax, 4, 3.9, "图例", size=5.8, color=MUTED, ha="left")
    _capsule(ax, 12.0, 3.9, 6.0, 2.2, "", fc=WHITE, ec=TEAL, size=5)
    _text(ax, 17.2, 3.9, "开始/结束", size=5.4, color=MUTED, ha="left")
    _rect(ax, 25.5, 3.9, 5.0, 2.2, "", fc=WHITE, ec=BLUE, size=5)
    _text(ax, 30.2, 3.9, "处理", size=5.4, color=MUTED, ha="left")
    _io(ax, 38.0, 3.9, 6.0, 2.2, "", fc=WHITE, ec=BLUE, size=5)
    _text(ax, 43.2, 3.9, "I/O", size=5.4, color=MUTED, ha="left")
    _diamond(ax, 50.5, 3.9, 6.0, 2.6, "", fc=WHITE, ec=AMBER, size=5)
    _text(ax, 55.5, 3.9, "判断", size=5.4, color=MUTED, ha="left")
    ax.add_patch(Rectangle((59.0, 2.8), 5.0, 2.2, facecolor="none",
                           edgecolor=GRAY, linewidth=0.8,
                           linestyle=(0, (3, 2)), zorder=3))
    _text(ax, 64.5, 3.9, "可选", size=5.4, color=MUTED, ha="left")

    _footer(
        ax,
        "说明：本图仅表达监测主链；数据分析、模型训练/评估、网络仿真页、实验评估为独立支撑页，"
        "不进入本链路；监测页内的丢包/故障模拟是可选步骤；虚线框表示可选操作，所有流程箭头均为实线。",
    )
    paths = _save(fig, outdir, "02_驾驶行为监测核心流程图")
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# 3. UML 2.5 时序图
# ---------------------------------------------------------------------------
def draw_sequence(outdir: Path) -> list[Path]:
    """UML 2.5 时序图：16:9，alt / loop / opt 组合片段。"""
    fig, ax = _new_axes()
    _header(
        ax,
        "图 3  驾驶行为监测与三级告警时序图",
        "UML 2.5 时序图 · 样本选择 → WSN 丢包仿真 → 模型预测 → 风险评分与三级告警 → 日志导出",
        "UML 2.5",
    )

    actors = [
        (18, "用户", "«actor»", GRAY, "#F7FAFC"),
        (44, "监测页面", "«boundary» MonitorPage", BLUE, BLUE_FILL),
        (70, "WSN 仿真器", "«service» WSSimulator", TEAL, TEAL_FILL),
        (96, "模型服务", "«service» ModelService", TEAL, TEAL_FILL),
        (122, "告警引擎", "«service» AlertService", ORANGE, ORANGE_FILL),
        (148, "告警日志", "«entity» AlertLog", PURPLE, PURPLE_FILL),
    ]
    for x, name, stereo, ec, fc in actors:
        ax.add_patch(Rectangle((x - 11, 73), 22, 6, facecolor=fc, edgecolor=ec,
                               linewidth=1.0, zorder=3))
        _text(ax, x, 77.3, name, size=7.0, bold=True)
        _text(ax, x, 74.8, stereo, size=5.4, color=MUTED)
        ax.plot([x, x], [73, 3.5], color=LINE, lw=0.85, linestyle=(0, (2.5, 2.5)),
                zorder=1)

    def activation(x, y0, y1):
        ax.add_patch(Rectangle((x - 0.65, y0), 1.3, y1 - y0,
                               facecolor="#DCE9F8", edgecolor=BLUE,
                               linewidth=0.7, zorder=2.5))

    activation(44, 70.0, 4.8)
    activation(70, 49.5, 39.0)
    activation(96, 58.0, 28.0)
    activation(122, 26.0, 16.0)
    activation(148, 9.0, 4.8)

    # alt：样本来源
    ax.add_patch(FancyBboxPatch((8, 59.5), 48, 12.5,
                                boxstyle="round,pad=0,rounding_size=0.4",
                                facecolor="none", edgecolor=GRAY,
                                linewidth=0.8, linestyle=(0, (3, 2)), zorder=2))
    _text(ax, 9.2, 71.1, "alt", size=6.6, color=INK, bold=True, ha="left")
    _text(ax, 9.5, 69.5, "[从测试集选择]", size=5.8, color=MUTED, ha="left")
    _text(ax, 9.5, 63.7, "[手动输入特征]", size=5.8, color=MUTED, ha="left")
    ax.plot([8, 56], [64.8, 64.8], color=GRAY, lw=0.7,
            linestyle=(0, (2, 2)), zorder=2)

    _arrow(ax, (18, 67.6), (44, 67.6), label="1a 选择测试样本",
           label_xy=(31, 66.7), label_size=5.8)
    _arrow(ax, (18, 62.0), (44, 62.0), label="1b 填写 10 项特征",
           label_xy=(31, 61.1), label_size=5.8)

    _arrow(ax, (44, 57.5), (96, 57.5), label="2 加载模型与阈值",
           label_xy=(70, 58.2), label_size=5.8)
    _arrow(ax, (96, 53.5), (44, 53.5), label="3 模型就绪", label_xy=(70, 54.8),
           label_size=5.8, ls=(0, (3, 2)))
    _arrow(ax, (44, 49.5), (70, 49.5),
           label="4 simulate_dataframe(df, loss, delay, seed)",
           label_xy=(57, 50.8), label_size=5.4)

    # loop：逐节点
    ax.add_patch(FancyBboxPatch((61, 41.5), 30, 7.0,
                                boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="none", edgecolor=GRAY,
                                linewidth=0.8, linestyle=(0, (3, 2)), zorder=2))
    _text(ax, 62.2, 47.6, "loop [N1…N4]", size=5.7, color=INK, bold=True,
          ha="left")
    _arrow(ax, (70, 45.2), (76, 45.2), color=GRAY, lw=0.9)
    ax.plot([76, 76], [45.2, 43.4], color=GRAY, lw=0.9, zorder=3)
    activation(76.2, 45.2, 43.4)
    _arrow(ax, (76, 43.4), (70, 43.4), color=GRAY, lw=0.9,
           ls=(0, (3, 2)))
    _text(ax, 77.6, 45.7, "5 发包；丢包/时延", size=5.4, color=INK, ha="left")
    _text(ax, 77.0, 43.8, "丢包 → NaN", size=5.4, color=MUTED, ha="left")

    _arrow(ax, (70, 39.5), (44, 39.5),
           label="6 merged 特征（NaN 保留）+ 完整率", label_xy=(57, 38.3),
           label_size=5.6, ls=(0, (3, 2)))
    _arrow(ax, (44, 35.5), (96, 35.5), label="7 predict_proba_frame(df)",
           label_xy=(70, 36.8), label_size=5.8)
    _arrow(ax, (96, 32.0), (101, 32.0), color=GRAY, lw=0.9)
    ax.plot([101, 101], [32.0, 30.4], color=GRAY, lw=0.9, zorder=3)
    activation(101.2, 32.0, 30.4)
    _arrow(ax, (101, 30.4), (96, 30.4), color=GRAY, lw=0.9,
           ls=(0, (3, 2)))
    _text(ax, 102.5, 32.0, "8 NaN 原生缺失处理", size=5.6, color=INK,
          ha="left")

    _arrow(ax, (96, 28.5), (44, 28.5),
           label="9 p_Safe / p_Agg / p_Dis / R", label_xy=(70, 29.8),
           label_size=5.7, ls=(0, (3, 2)))
    _arrow(ax, (44, 24.5), (122, 24.5),
           label="10 assess_record(row, probs, thresholds)",
           label_xy=(83, 25.8), label_size=5.5)
    _arrow(ax, (122, 21.0), (127, 21.0), color=GRAY, lw=0.9)
    ax.plot([127, 127], [21.0, 19.4], color=GRAY, lw=0.9, zorder=3)
    activation(127.2, 21.0, 19.4)
    _arrow(ax, (127, 19.4), (122, 19.4), color=GRAY, lw=0.9,
           ls=(0, (3, 2)))
    _text(ax, 128.5, 21.0, "11 阈值映射 + 规则合并", size=5.5, color=INK,
          ha="left")

    _arrow(ax, (122, 17.0), (44, 17.0),
           label="12 Assessment(level, reasons, completeness)",
           label_xy=(83, 18.3), label_size=5.4, ls=(0, (3, 2)))
    _arrow(ax, (44, 13.5), (18, 13.5),
           label="13 显示概率、风险与告警", label_xy=(31, 14.8),
           label_size=5.6, ls=(0, (3, 2)))

    # opt：写入/导出
    ax.add_patch(FancyBboxPatch((8, 3.8), 148, 7.7,
                                boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="none", edgecolor=GRAY,
                                linewidth=0.8, linestyle=(0, (3, 2)), zorder=2))
    _text(ax, 9.2, 10.7, "opt [用户确认写入 / 导出]", size=5.9, color=INK,
          bold=True, ha="left")
    _arrow(ax, (44, 8.5), (148, 8.5), label="14 append(record)",
           label_xy=(96, 9.6), label_size=5.6)
    _arrow(ax, (148, 5.5), (44, 5.5), label="15 写入 / 导出完成",
           label_xy=(96, 4.7), label_size=5.6, ls=(0, (3, 2)))

    # 注释：丢包不插补
    ax.add_patch(Polygon([(2, 46.8), (31, 46.8), (31, 42.3),
                          (29.5, 40.6), (2, 40.6)], closed=True,
                         facecolor=AMBER_FILL, edgecolor=AMBER,
                         linewidth=0.7, zorder=5))
    _text(ax, 4, 43.8, "丢包特征不插补\n保持 NaN", size=5.6, color=INK,
          ha="left", linespacing=1.2)
    ax.plot([31, 43], [45.0, 48.5], color=AMBER, lw=0.7,
            linestyle=(0, (2, 2)), zorder=5)

    # 图例
    lx, ly = 6, 2.3
    _text(ax, lx, ly, "图例：", size=5.5, color=MUTED, ha="left")
    _arrow(ax, (19, ly), (27, ly), color=GRAY, lw=0.8)
    _text(ax, 29, ly, "同步消息", size=5.3, color=MUTED, ha="left")
    _arrow(ax, (42, ly), (50, ly), color=GRAY, lw=0.8, ls=(0, (3, 2)))
    _text(ax, 52, ly, "返回消息", size=5.3, color=MUTED, ha="left")
    ax.add_patch(Rectangle((66, ly - 0.9), 1.4, 2.2, facecolor="#DCE9F8",
                           edgecolor=BLUE, linewidth=0.6))
    _text(ax, 69, ly, "激活期", size=5.3, color=MUTED, ha="left")
    ax.add_patch(FancyBboxPatch((79, ly - 1.0), 5, 2.1,
                                boxstyle="round,pad=0,rounding_size=0.2",
                                facecolor="none", edgecolor=GRAY, linewidth=0.7,
                                linestyle=(0, (2, 2))))
    _text(ax, 85.5, ly, "组合片段", size=5.3, color=MUTED, ha="left")
    _text(ax, 104, ly, "alt / loop / opt 按 UML 2.5 记法", size=5.3,
          color=MUTED, ha="left")

    _text(
        ax,
        6,
        0.8,
        "说明：WSN 为 Python 表格逻辑仿真，不是真实无线硬件或网络协议；"
        "缺失特征不做插补，直接交给 LightGBM 原生缺失值处理。",
        size=5.7,
        color=MUTED,
        ha="left",
    )
    paths = _save(fig, outdir, "03_系统时序图")
    plt.close(fig)
    return paths


# 4. UML 2.5 类图
# ---------------------------------------------------------------------------
def _class_box(ax, x, y, w, h, name, stereo, attrs, methods, fill, edge):
    top = y + h / 2
    header = 2.9
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=WHITE,
                           edgecolor=edge, linewidth=0.95, zorder=3))
    ax.add_patch(Rectangle((x - w / 2, top - header), w, header, facecolor=fill,
                           edgecolor=edge, linewidth=0.95, zorder=3.1))
    _text(ax, x, top - 0.85, stereo, size=5.1, color=MUTED, zorder=4)
    _text(ax, x, top - 2.0, name, size=7.0, bold=True, zorder=4)

    cursor = top - header - 0.2
    if attrs:
        for i, line in enumerate(attrs):
            _text(ax, x - w / 2 + 0.6, cursor - 0.8 - i * 1.28, line,
                  size=5.35, ha="left", zorder=4)
        cursor -= 0.8 + len(attrs) * 1.28 + 0.1
    else:
        # 保持 UML 三段式：即使没有属性，也留出空的属性区
        cursor = top - header - 1.0
    ax.plot([x - w / 2, x + w / 2], [cursor, cursor], color=edge,
            lw=0.5, zorder=4)
    if methods:
        start = cursor - 0.8
        for i, line in enumerate(methods):
            _text(ax, x - w / 2 + 0.6, start - i * 1.28, line, size=5.3,
                  ha="left", zorder=4)


def _dep(ax, p, q, label=None, label_xy=None):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="->",
            mutation_scale=8.0,
            linewidth=0.8,
            color=GRAY,
            linestyle=(0, (2.5, 2.2)),
            shrinkA=0,
            shrinkB=0,
            zorder=2.4,
        )
    )
    if label:
        mx, my = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        if label_xy:
            mx, my = label_xy
        _text(ax, mx, my, label, size=5.3, color=GRAY,
              bbox=dict(boxstyle="round,pad=0.10", fc=WHITE, ec="none", alpha=0.94),
              zorder=4)


def _diamond_uml(ax, center, direction, filled=True, size=1.0):
    dx, dy = direction
    n = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / n, dy / n
    vx, vy = -uy, ux
    cx, cy = center
    pts = [
        (cx + ux * size, cy + uy * size),
        (cx + vx * size * 0.55, cy + vy * size * 0.55),
        (cx - ux * size, cy - uy * size),
        (cx - vx * size * 0.55, cy - vy * size * 0.55),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=GRAY if filled else WHITE,
                         edgecolor=GRAY, linewidth=0.8, zorder=3.4))


def draw_class(outdir: Path) -> list[Path]:
    fig, ax = _new_axes()
    _header(
        ax,
        "图 4  系统 UML 类图",
        "UML 2.5 类图 · 服务类为模块职责抽象，领域字段对应 src/ 实现",
        "UML 2.5",
    )

    # 两个分层区域
    ax.add_patch(
        FancyBboxPatch(
            (4, 63), 152, 16,
            boxstyle="round,pad=0,rounding_size=0.7",
            facecolor="#F7FAFC", edgecolor=LINE, linewidth=0.9, zorder=0,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (4, 20), 152, 39,
            boxstyle="round,pad=0,rounding_size=0.7",
            facecolor="#F7FCFB", edgecolor="#C8E3DD", linewidth=0.9, zorder=0,
        )
    )
    _text(ax, 7, 77.0, "服务层 / Service Layer", size=8.6, color=NAVY,
          bold=True, ha="left")
    _text(ax, 7, 56.5, "领域模型层 / Domain Model", size=8.6, color=TEAL,
          bold=True, ha="left")

    sy, sh, sw = 70.0, 12.0, 23.0
    services = [
        (15.5, "DataService", BLUE_FILL, BLUE,
         ["+ load_dataset(cfg, path)", "+ validate_dataset(df)",
          "+ split_dataset(df, cfg)", "+ dataset_report(df)"]),
        (40.0, "ModelService", TEAL_FILL, TEAL,
         ["+ train_model(train, val)", "+ predict_proba_frame(m, df)",
          "+ evaluate_model(m, df)", "+ save_model() / load_model()"]),
        (64.5, "WSSimulator", TEAL_FILL, TEAL,
         ["+ build_nodes(cfg)", "+ simulate_dataframe(df, …)",
          "+ stats_table(stats)"]),
        (89.0, "AlertService", ORANGE_FILL, ORANGE,
         ["+ calibrate_thresholds(…)", "+ assess_record(row, probs)",
          "+ assess_dataframe(df, pred)"]),
        (113.5, "ExperimentService", PURPLE_FILL, PURPLE,
         ["+ run_experiment_1/2/3()", "+ run_all_experiments()",
          "+ write_manifest()"]),
        (138.0, "Dashboard", PURPLE_FILL, PURPLE,
         ["+ render_overview()", "+ render_monitor()",
          "+ render_experiments()"]),
    ]
    for x, name, fill, edge, methods in services:
        _class_box(ax, x, sy, sw, sh, name, "«service»", [], methods, fill, edge)

    dy, dh, dw = 38.0, 15.0, 20.0
    domains = [
        (14.0, "SplitResult", "«dataclass»",
         ["+ train: DataFrame", "+ validation: DataFrame", "+ test: DataFrame",
          "+ seed: int"], []),
        (35.6, "TrainedModel", "«dataclass»",
         ["+ model: LGBMClassifier", "+ features: list[str]",
          "+ classes: list[str]", "+ trained_at: str", "+ params: dict",
          "+ data_summary: dict"], []),
        (57.2, "SensorNode", "«dataclass»",
         ["+ node_id: str", "+ name: str", "+ features: tuple[str, …]"], []),
        (78.8, "WSNResult", "«dataclass»",
         ["+ merged: DataFrame", "+ packet_log: DataFrame", "+ stats: dict",
          "+ config: dict"], []),
        (100.4, "Rule", "«dataclass»",
         ["+ id: str", "+ field: str", "+ operator: str", "+ value: float",
          "+ severity: int", "+ label: str", "+ message: str"], []),
        (122.0, "Assessment", "«dataclass»",
         ["+ risk_score: float", "+ model_level: int", "+ rule_level: int",
          "+ level: int", "+ level_label: str", "+ reasons: list[str]",
          "+ feature_completeness: float"], []),
        (143.6, "AlertLog", "«entity»",
         ["+ path: Path", "+ COLUMNS: list[str]"],
         ["+ append(record)", "+ load() / filter()", "+ export(path)"]),
    ]
    for x, name, stereo, attrs, methods in domains:
        _class_box(ax, x, dy, dw, dh, name, stereo, attrs, methods,
                   "#F8FAFC", GRAY)

    # 依赖 / 组合 / 聚合
    _dep(ax, (15.5, 63.8), (14.0, 45.5), "«create» 1", label_xy=(18.0, 53.0))
    _dep(ax, (40.0, 63.8), (35.6, 45.5), "«create» 1", label_xy=(38.0, 53.0))

    # 组合：WSSimulator *-- SensorNode
    _diamond_uml(ax, (64.5, 63.1), (0, -1), True, 0.85)
    ax.plot([64.5, 63.5], [62.4, 45.5], color=GRAY, lw=0.9, zorder=2.6)
    _text(ax, 65.7, 60.0, "1", size=5.4, color=GRAY, ha="left")
    _text(ax, 58.8, 47.0, "1..4", size=5.4, color=GRAY)

    _dep(ax, (64.5, 63.8), (78.8, 45.5), "«create» 1", label_xy=(70.5, 53.0))
    _dep(ax, (89.0, 63.8), (100.4, 45.5), "0..*", label_xy=(94.0, 53.0))
    _dep(ax, (89.0, 63.8), (122.0, 45.5), "«create» 0..*", label_xy=(103.0, 53.0))
    _dep(ax, (138.0, 63.8), (143.6, 45.5), "读取 / 导出", label_xy=(139.0, 53.0))

    # 聚合：AlertLog o-- Assessment
    ax.plot([122.0, 122.0], [30.5, 27.5], color=GRAY, lw=0.9, zorder=2.6)
    ax.plot([122.0, 143.6], [27.5, 27.5], color=GRAY, lw=0.9, zorder=2.6)
    ax.plot([143.6, 143.6], [27.5, 30.5], color=GRAY, lw=0.9, zorder=2.6)
    _diamond_uml(ax, (143.6, 30.5), (0, 1), False, 0.9)
    _text(ax, 131.0, 25.4, "记录 0..*", size=5.4, color=GRAY)

    # 图例
    ly = 8.0
    _text(ax, 6, ly, "图例：", size=6.4, color=MUTED, ha="left")
    _text(ax, 17, ly, "+ 公共成员", size=6.0, color=MUTED, ha="left")
    _text(ax, 31, ly, "- 私有成员", size=6.0, color=MUTED, ha="left")
    _text(ax, 45, ly, "# 保护成员", size=6.0, color=MUTED, ha="left")
    _text(ax, 60, ly, "*-- 组合（1 : 1..4）", size=6.0, color=MUTED, ha="left")
    _text(ax, 83, ly, "o-- 聚合（记录 0..*）", size=6.0, color=MUTED, ha="left")
    _text(ax, 105, ly, "..> 依赖 / «create»", size=6.0, color=MUTED, ha="left")

    _text(
        ax,
        6,
        4.0,
        "实现说明：Python 代码以模块函数 + dataclass 组织；图中把模块职责抽象为服务类，"
        "字段与方法对应 src/data.py、src/model.py、src/wsn.py、src/alerts.py、"
        "src/experiments.py 与 ui/ 页面。",
        size=6.0,
        color=MUTED,
        ha="left",
    )
    paths = _save(fig, outdir, "04_系统UML类图")
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=r"E:\大四上\无线传感")
    parser.add_argument(
        "--only",
        choices=("usecase", "flow", "sequence", "class", "all"),
        default="all",
    )
    args = parser.parse_args()
    outdir = Path(args.outdir)
    produced: list[Path] = []
    if args.only in ("usecase", "all"):
        produced += draw_usecase(outdir)
    if args.only in ("flow", "all"):
        produced += draw_coreflow(outdir)
    if args.only in ("sequence", "all"):
        produced += draw_sequence(outdir)
    if args.only in ("class", "all"):
        produced += draw_class(outdir)
    print("生成完成：")
    for p in produced:
        print(" ", p)


if __name__ == "__main__":
    main()
