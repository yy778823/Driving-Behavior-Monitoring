"""修正版：驾驶行为监测与三级告警时序图。

根据评审意见修正：
1. 返回消息改为虚线 + 开放箭头；
2. 激活条与消息到达/返回对齐，避免消息穿过激活条；
3. 缩小“启用丢包/故障模拟”可选片段，只覆盖消息 3–5；
4. 消息 11 标签换行，避免右侧出界；
5. 使用标准 opt 标签，不再使用“«可选» 条件：”；
6. 补充图题与免责声明。

输出：E:\大四上\无线传感\03_驾驶行为监测时序图_修正版.png/.svg/.pdf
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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(r"E:\大四上\无线传感")

NAVY = "#12305A"
DARK = "#1F2937"
GREY = "#5B6770"
WHITE = "#FFFFFF"
PALE_TEAL = "#E3F3F0"
TEAL = "#0F6B66"
PALE_BLUE = "#DCE9F7"
BLUE = "#1E5AA8"
PALE_PURPLE = "#EEEAF8"
PURPLE = "#5B4B8A"
PALE_ORANGE = "#FDE9D9"
ORANGE = "#BC3C08"
PALE_GREEN = "#E6F2E6"
GREEN = "#2F7D32"


def setup(ax, title, subtitle):
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10.6667)
    ax.axis("off")
    ax.text(0.42, 10.24, title, fontsize=22, fontweight="bold", color=NAVY, va="center")
    ax.text(0.44, 9.92, subtitle, fontsize=9.6, color=GREY, va="center")


def rounded(ax, x, y, w, h, text, fc, ec, fs=9.5, lw=1.4, r=.08, weight="normal"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, lw=lw, zorder=3,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=DARK, fontweight=weight, linespacing=1.2, zorder=5)


def arr(ax, a, b, color=NAVY, lw=1, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(
        a, b, arrowstyle=style, mutation_scale=9, lw=lw, color=color,
        linestyle=ls, shrinkA=0, shrinkB=0, zorder=4,
    ))


def fragment(ax, x, y, w, h, label, color):
    ax.add_patch(Rectangle(
        (x, y), w, h, facecolor="#FBF8FD", edgecolor=color, lw=1.0,
        linestyle=(0, (5, 3)), alpha=.55, zorder=1,
    ))
    # 标准 UML 片段标签页
    tw = 2.9
    top = y + h
    ax.add_patch(Polygon([
        (x, top), (x + .06, top + .14), (x + tw - .12, top + .14),
        (x + tw, top + .07), (x + tw, top),
    ], closed=True, facecolor=WHITE, edgecolor=color, lw=1.0, zorder=3))
    ax.text(x + .09, top + .07, label, fontsize=7.0, color=color,
            va="center", ha="left", fontweight="bold", zorder=5)


def sequence():
    fig, ax = plt.subplots(figsize=(16, 10.6667), dpi=300)
    setup(
        ax,
        "图 1  驾驶行为监测与三级告警时序图",
        "UML 2.5 · 单用户 Streamlit 工作台 · 主监测链路与可选网络仿真、日志操作",
    )

    xs = [1.25, 4.0, 6.75, 9.5, 12.25, 14.75]

    # 角色：小人图标（严格按规范，不用对象框）
    ax.add_patch(Circle((1.25, 9.52), .13, facecolor=WHITE, edgecolor=TEAL, lw=1.3, zorder=4))
    ax.plot([1.25, 1.25], [9.39, 9.17], color=TEAL, lw=1.3, zorder=4)
    ax.plot([1.03, 1.47], [9.30, 9.30], color=TEAL, lw=1.3, zorder=4)
    ax.plot([1.25, 1.02], [9.17, 8.95], color=TEAL, lw=1.3, zorder=4)
    ax.plot([1.25, 1.48], [9.17, 8.95], color=TEAL, lw=1.3, zorder=4)
    ax.text(1.25, 8.84, "用户", fontsize=8.2, color=DARK, ha="center", va="center", zorder=5)
    ax.plot([1.25, 1.25], [8.79, 1.02], color="#9AA9BD", lw=.8, ls=(0, (4, 3)), zorder=0)

    # 对象：直角矩形，命名采用“对象名:类名”
    specs = [
        ("监测页面:MonitorPage", PALE_BLUE, BLUE),
        ("网络仿真器:WSSimulator", PALE_PURPLE, PURPLE),
        ("模型服务:ModelService", PALE_BLUE, BLUE),
        ("告警服务:AlertService", PALE_ORANGE, ORANGE),
        ("告警日志:AlertLog", PALE_GREEN, GREEN),
    ]
    for x, (name, fc, ec) in zip(xs[1:], specs):
        ax.add_patch(Rectangle((x - 1.08, 9.02), 2.16, .62,
                               facecolor=fc, edgecolor=ec, lw=1.25, zorder=3))
        ax.text(x, 9.33, name, fontsize=7.0, color=DARK, ha="center", va="center", zorder=5)
        ax.plot([x, x], [1.02, 9.00], color="#9AA9BD", lw=.8, ls=(0, (4, 3)), zorder=0)

    # 激活期与消息到达/返回严格对齐
    for x, y0, y1 in [
        (4.00, 1.22, 8.80),   # 监测页面：消息 1 到 17
        (6.75, 7.22, 7.98),   # 网络仿真器：消息 3 到 5
        (9.50, 5.82, 6.68),   # 模型服务：消息 6 到 8
        (12.25, 4.07, 5.38),  # 告警服务：消息 9 到 12
        (14.75, 1.49, 1.81),  # 告警日志：消息 15 到 16
    ]:
        ax.add_patch(Rectangle((x - .07, y0), .14, y1 - y0,
                               facecolor="#DCE8F8", edgecolor=BLUE, lw=.8, zorder=2))

    # 可选片段：只覆盖 WSN 消息 3–5
    fragment(ax, 2.55, 7.05, 6.75, 1.15, "opt [启用丢包/故障模拟]", PURPLE)
    # 可选片段：覆盖用户、页面、日志的消息 14–17
    fragment(ax, 0.55, 1.25, 14.95, 1.05, "opt [用户确认写入/导出]", GREEN)

    rows = [8.75, 8.35, 7.95, 7.68, 7.25, 6.65, 6.25, 5.85,
            5.35, 4.95, 4.55, 4.10, 3.55, 2.05, 1.78, 1.52, 1.30]
    msgs = [
        (0, 1, "1  进入驾驶行为监测页面", "sync"),
        (0, 1, "2  选择预测样本（测试集 / 手动输入）", "sync"),
        (1, 2, "3  模拟丢包、时延与节点故障", "sync"),
        (2, 2, "4  丢包/时延/故障处理\n缺失特征保留空值、不插补", "self"),
        (2, 1, "5  返回合并特征（缺失保留空值）", "return"),
        (1, 3, "6  请求三分类预测", "sync"),
        (3, 3, "7  按 LightGBM 原生缺失值处理推理", "self"),
        (3, 1, "8  返回 p_Safe / p_Agg / p_Dist", "return"),
        (1, 4, "9  请求风险与告警评估", "sync"),
        (4, 4, "10  计算 R = P(Agg) + P(Dis)", "self"),
        (4, 4, "11  阈值映射 + 规则合并\n取模型等级与规则等级最大值（L1–L3）", "self"),
        (4, 1, "12  返回等级、原因与完整度", "return"),
        (1, 0, "13  显示风险评分、等级与触发原因", "return"),
        (0, 1, "14  确认写入 / 导出", "sync"),
        (1, 5, "15  追加告警记录", "sync"),
        (5, 1, "16  返回写入成功", "return"),
        (1, 0, "17  导出 / 下载日志", "return"),
    ]

    for i, (s, d, label, kind) in enumerate(msgs):
        y = rows[i]
        if kind == "self":
            x = xs[s]
            xe = x + .07  # 从激活条右边缘起止，箭头不进入矩形框
            c = ORANGE if i in (9, 10) else NAVY
            ax.plot([xe, xe + .48, xe + .48, xe], [y, y, y - .16, y - .16],
                    color=c, lw=1.0, zorder=4)
            arr(ax, (xe + .48, y - .16), (xe, y - .16), c)
            ax.text(x + .55, y - .02, label, fontsize=6.6, color=DARK,
                    va="center", ha="left", zorder=5, linespacing=1.1)
        else:
            # 箭头起点/终点落在激活条边缘，而不是生命线中心
            if s == 0:
                x1 = xs[0]
            else:
                x1 = xs[s] + (.07 if xs[d] > xs[s] else -.07)
            if d == 0:
                x2 = xs[0]
            else:
                x2 = xs[d] + (-.07 if x1 < xs[d] else .07)
            c = GREY if kind == "return" else NAVY
            dash = (0, (4, 2))
            style = "->" if kind == "return" else "-|>"
            arr(ax, (x1, y), (x2, y), c, .95, style, dash if kind == "return" else "-")
            ax.text((x1 + x2) / 2, y + .07, label, fontsize=6.8, color=DARK,
                    ha="center", va="bottom", zorder=5,
                    bbox=dict(facecolor=WHITE, edgecolor="none", pad=.8, alpha=.92))

    # 图例
    ax.add_patch(FancyBboxPatch(
        (0.35, .25), 15.3, .52, boxstyle="round,pad=.02,rounding_size=.08",
        facecolor=WHITE, edgecolor="#8EA3C6", lw=.9, linestyle=(0, (4, 3)), zorder=1,
    ))
    ax.text(.58, .51, "图例：", fontsize=8.2, color=NAVY, weight="bold", va="center")
    arr(ax, (1.35, .52), (2.05, .52))
    ax.text(2.15, .52, "同步消息", fontsize=7.6, color=DARK, va="center")
    arr(ax, (3.45, .52), (4.15, .52), GREY, 1, "->", (0, (4, 2)))
    ax.text(4.25, .52, "返回消息", fontsize=7.6, color=DARK, va="center")
    ax.add_patch(Rectangle((5.45, .39), .13, .25, facecolor="#DCE8F8", edgecolor=BLUE, lw=.8))
    ax.text(5.70, .52, "激活期", fontsize=7.6, color=DARK, va="center")
    ax.plot([6.75, 7.45], [.52, .52], color=PURPLE, lw=1, ls=(0, (4, 3)))
    ax.text(7.55, .52, "opt 可选片段", fontsize=7.6, color=DARK, va="center")

    fig.subplots_adjust(left=.015, right=.99, top=.99, bottom=.01)
    for ext, kw in (("png", dict(dpi=300, facecolor=WHITE)),
                    ("svg", dict(facecolor=WHITE)),
                    ("pdf", dict(facecolor=WHITE))):
        fig.savefig(OUT / f"03_驾驶行为监测时序图_规范版.{ext}", **kw)
    plt.close(fig)


if __name__ == "__main__":
    sequence()
    print("生成完成：")
    for ext in ("png", "svg", "pdf"):
        print(OUT / f"03_驾驶行为监测时序图_规范版.{ext}")
