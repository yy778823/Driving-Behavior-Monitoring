"""按用户给定的“系统使用流程图”版式重绘。

版式：
- 主链居中：开始 → 进入监测页 → 选择样本 → 是否启用网络仿真？ → 风险预测 → 风险评分 → 风险等级？ → L1/L2/L3 → 写入日志 → 结束
- 左侧为“是”分支：进入网络仿真页 → 设置参数 → 运行 → 显示 PDR/时延/完整率/日志 → 回到风险预测
- 右侧为“否”分支：跳过仿真，直接进入风险预测

输出：E:\大四上\无线传感\02_系统使用流程图_新版.png/.svg/.pdf
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "artifacts" / ".mplcache"))
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "path"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["font.family"] = "sans-serif"

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(r"E:\大四上\无线传感")
NAVY = "#12305A"
DARK = "#10233D"
GREY = "#5B6770"
WHITE = "#FFFFFF"
BLUE = "#1E5AA8"
BLUE_FILL = "#DCE9F7"
TEAL = "#0F6B66"
TEAL_FILL = "#D9F2EA"
ORANGE = "#BC3C08"
ORANGE_FILL = "#FDE4CB"
GREEN = "#2F7D32"
GREEN_FILL = "#E6F2E6"


def _text(ax, x, y, s, size=9.0, color=DARK, weight="normal", ha="center", va="center"):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va,
            fontweight=weight, linespacing=1.22, zorder=8)


def box(ax, x, y, w, h, text, fill=BLUE_FILL, edge=BLUE, size=9.0, r=.10, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fill, edgecolor=edge, linewidth=1.25, zorder=3))
    _text(ax, x + w / 2, y + h / 2, text, size=size, weight=weight)


def capsule(ax, x, y, w, h, text, fill=TEAL_FILL, edge=TEAL, size=9.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h/2}",
                                facecolor=fill, edgecolor=edge, linewidth=1.3, zorder=3))
    _text(ax, x + w / 2, y + h / 2, text, size=size)


def diamond(ax, cx, cy, w, h, text, size=8.6):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=ORANGE_FILL, edgecolor=ORANGE,
                         linewidth=1.25, zorder=3))
    _text(ax, cx, cy, text, size=size)


def io_box(ax, x, y, w, h, text, size=9.2):
    pts = [(x, y), (x + w - .28, y), (x + w, y + h), (x + .28, y + h)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=BLUE_FILL, edgecolor=BLUE,
                         linewidth=1.25, zorder=3))
    _text(ax, x + w / 2, y + h / 2, text, size=size)


def arrow(ax, p, q, color=NAVY, lw=1.15):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=4))


def path_arrow(ax, pts, color=NAVY, lw=1.15):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=2)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw)


def build():
    fig, ax = plt.subplots(figsize=(16, 10.6667), dpi=300)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10.6667)
    ax.axis("off")

    # 标题
    ax.text(.45, 10.22, "系统使用流程图", fontsize=19, fontweight="bold", color=NAVY, va="center")

    # 主链中心线 x=9.9
    cx = 9.9
    mw = 5.35
    lx = cx - mw / 2

    # 开始
    capsule(ax, cx - 1.0, 9.48, 2.0, .60, "开始", size=9.8)
    # 进入、选择
    box(ax, lx, 8.70, mw, .60, "用户：进入驾驶行为监测页面", size=9.4)
    box(ax, lx, 7.90, mw, .60, "用户：选择预测样本", size=9.4)
    # 是否启用网络仿真
    diamond(ax, cx, 7.35, 2.5, .88, "是否启用网络仿真？", size=8.4)

    # 风险预测、风险评分
    box(ax, lx, 6.02, mw, .60, "系统：进行风险预测", size=9.4)
    box(ax, lx, 5.20, mw, .60, "系统：计算风险评分", size=9.4)

    # 风险等级
    diamond(ax, cx, 4.50, 2.5, .88, "风险等级？", size=8.8)

    # L1/L2/L3
    lw = 1.55
    l1x, l2x, l3x = 8.30, 9.90, 11.50
    box(ax, l1x - lw / 2, 3.38, lw, .62, "L1：一级提醒", fill=BLUE_FILL, edge=BLUE, size=8.8)
    box(ax, l2x - lw / 2, 3.38, lw, .62, "L2：二级预警", fill=BLUE_FILL, edge=BLUE, size=8.8)
    box(ax, l3x - lw / 2, 3.38, lw, .62, "L3：三级告警", fill=BLUE_FILL, edge=BLUE, size=8.8)

    # 日志、结束
    io_box(ax, lx, 2.24, mw, .62, "系统：写入告警日志", size=9.3)
    capsule(ax, cx - 1.15, 1.34, 2.3, .58, "结束 / 退出系统", size=9.0)

    # 左侧网络仿真面板
    sx, sw = 0.65, 4.15
    box(ax, sx, 7.06, sw, .58, "用户：进入网络仿真页面", size=8.1)
    box(ax, sx, 6.24, sw, .64, "设置丢包率、时延、种子、\n样本数与故障节点", size=7.9)
    box(ax, sx, 5.42, sw, .58, "系统：运行网络仿真", size=8.4)
    box(ax, sx, 4.60, sw, .62, "显示 PDR、平均时延、\n完整率与通信日志", size=7.9)

    # 是分支：决策左端 → 左侧第一框
    arrow(ax, (cx - 1.25, 7.35), (sx + sw, 7.35))
    _text(ax, 7.00, 7.51, "是", size=8.8, color=DARK)

    # 左侧纵向
    arrow(ax, (sx + sw / 2, 7.06), (sx + sw / 2, 6.88))
    arrow(ax, (sx + sw / 2, 6.24), (sx + sw / 2, 6.00))
    arrow(ax, (sx + sw / 2, 5.42), (sx + sw / 2, 5.18))

    # 否分支：决策右端 → 绕到风险预测上方
    path_arrow(ax, [(cx + 1.25, 7.35), (13.28, 7.35), (13.28, 6.76),
                    (cx, 6.76), (cx, 6.62)])
    _text(ax, 11.75, 7.51, "否", size=8.8, color=DARK)

    # 主链纵向
    arrow(ax, (cx, 9.48), (cx, 9.30))
    arrow(ax, (cx, 8.70), (cx, 8.50))
    arrow(ax, (cx, 7.90), (cx, 7.79))
    
    arrow(ax, (cx, 6.02), (cx, 5.80))
    arrow(ax, (cx, 5.20), (cx, 4.94))

    # 风险等级 → L1/L2/L3
    path_arrow(ax, [(cx - 1.25, 4.50), (l1x, 4.50), (l1x, 4.00)])
    arrow(ax, (cx, 4.06), (cx, 4.00))
    path_arrow(ax, [(cx + 1.25, 4.50), (l3x, 4.50), (l3x, 4.00)])

    # 左侧仿真结果回到风险预测
    path_arrow(ax, [(sx + sw, 4.89), (6.30, 4.89), (6.30, 6.32), (lx, 6.32)])

    # L1/L2/L3 汇聚到日志
    ax.plot([l1x, l1x], [3.38, 3.00], color=NAVY, lw=1.15, zorder=2)
    ax.plot([l2x, l2x], [3.38, 3.00], color=NAVY, lw=1.15, zorder=2)
    ax.plot([l3x, l3x], [3.38, 3.00], color=NAVY, lw=1.15, zorder=2)
    ax.plot([l1x, l3x], [3.00, 3.00], color=NAVY, lw=1.15, zorder=2)
    arrow(ax, (cx, 3.00), (cx, 2.86))

    # 日志 → 结束
    arrow(ax, (cx, 2.24), (cx, 1.92))


    # 图例（像时序图一样放在底部）
    ax.add_patch(FancyBboxPatch((.45, .35), 15.1, .85,
                                boxstyle="round,pad=.01,rounding_size=.08",
                                facecolor=WHITE, edgecolor="#8EA3C6", lw=.85,
                                linestyle=(0, (4, 3)), zorder=2))

    _text(ax, .75, .78, "图例：", size=8.4, color=NAVY, weight="bold", ha="left")

    capsule(ax, 1.55, .60, .78, .30, "", size=7.0)
    _text(ax, 2.45, .75, "开始/结束", size=7.4, color=DARK, ha="left")

    box(ax, 3.75, .56, .78, .38, "", size=7.0, r=.06)
    _text(ax, 4.65, .75, "处理", size=7.4, color=DARK, ha="left")

    diamond(ax, 6.20, .75, .44, .38, "", size=7.0)
    _text(ax, 6.85, .75, "判断", size=7.4, color=DARK, ha="left")

    io_box(ax, 8.05, .55, .78, .38, "", size=7.0)
    _text(ax, 8.95, .75, "输入/输出", size=7.4, color=DARK, ha="left")

    arrow(ax, (11.20, .75), (11.95, .75))
    _text(ax, 12.08, .75, "流程方向", size=7.4, color=DARK, ha="left")

    fig.subplots_adjust(left=.012, right=.992, top=.992, bottom=.008)
    for ext, kw in (("png", dict(dpi=300, facecolor=WHITE)),
                    ("svg", dict(facecolor=WHITE)),
                    ("pdf", dict(facecolor=WHITE))):
        fig.savefig(OUT / f"02_系统使用流程图_新版.{ext}", **kw)
    plt.close(fig)


if __name__ == "__main__":
    build()
    print("生成完成：")
    for ext in ("png", "svg", "pdf"):
        print(OUT / f"02_系统使用流程图_新版.{ext}")
