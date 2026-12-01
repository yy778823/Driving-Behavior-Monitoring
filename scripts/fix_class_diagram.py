"""按评审意见重绘的 UML 类图。

重点修正：
1. 服务层排成一行，领域层排成一行，依赖线走两层之间的通道，不穿类框；
2. 依赖关系使用虚线 + 开放箭头；
3. 组合菱形贴在“网络仿真器”一端，聚合空心菱形贴在“告警日志”一端；
4. “告警规则”关系改为“使用”，不是“创建”；
5. 字段/方法一行一个，公开字段用 +，私有字段用 -。

输出：E:\大四上\无线传感\04_系统UML类图_规范版.png/.svg/.pdf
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(r"E:\大四上\无线传感")
NAVY = "#12305A"
DARK = "#1F2937"
GREY = "#5B6770"
WHITE = "#FFFFFF"
PALE_BLUE = "#DCE9F7"
BLUE = "#1E5AA8"
BLUE_HDR = "#C9DCF2"
PALE_TEAL = "#E3F3F0"
TEAL = "#0F6B66"
TEAL_HDR = "#CBE8E3"
PALE_ORANGE = "#FDE9D9"
ORANGE = "#BC3C08"
ORANGE_HDR = "#F8D3B9"
PALE_PURPLE = "#EEEAF8"
PURPLE = "#5B4B8A"
PURPLE_HDR = "#DCD4EF"
PALE_GREEN = "#E6F2E6"
GREEN = "#2F7D32"


def setup(ax):
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10.6667)
    ax.axis("off")
    ax.text(.42, 10.24, "图 2  系统 UML 类图", fontsize=22, fontweight="bold", color=NAVY, va="center")
    ax.text(.44, 9.92,
            "UML 2.5 · 监测核心类图；实验服务等支撑模块不在本图范围；类型为代码类型",
            fontsize=9.2, color=GREY, va="center")


def _text(ax, x, y, s, size=5.2, color=DARK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=6,
            linespacing=1.12, **kw)


def class_box(ax, x, y, w, h, name, stereo, fields, ops, fc, ec):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=WHITE, edgecolor=ec, lw=1.15, zorder=4))
    hh = .55
    ax.add_patch(Rectangle((x, y + h - hh), w, hh, facecolor=fc, edgecolor=ec, lw=1.15, zorder=5))
    ax.plot([x, x + w], [y + h - hh, y + h - hh], color=ec, lw=.85, zorder=6)
    _text(ax, x + w / 2, y + h - .17, name, size=7.4, color=NAVY, weight="bold")
    _text(ax, x + w / 2, y + h - .41, stereo, size=4.8, color=GREY)

    if fields:
        _text(ax, x + .09, y + h - .68, "\n".join(fields), size=5.8, color=DARK,
              ha="left", va="top")

    if ops:
        sep = y + .72
        ax.plot([x, x + w], [sep, sep], color=ec, lw=.75, zorder=4)
        _text(ax, x + .09, sep - .08, "\n".join(ops), size=5.8, color=DARK,
              ha="left", va="top")
    else:
        # 保留空的“方法”分隔区，符合三段式类框
        ax.plot([x, x + w], [y + .30, y + .30], color=ec, lw=.65, zorder=4)


def path_arrow(ax, pts, color=GREY, lw=.9):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw,
                linestyle=(0, (3, 2)), zorder=2)
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1], arrowstyle="->", mutation_scale=8, color=color,
        lw=lw, linestyle=(0, (3, 2)), shrinkA=0, shrinkB=0, zorder=3,
    ))


def _label(ax, x, y, s, color=GREY, size=5.0, ha="center"):
    _text(ax, x, y, s, size=size, color=color, ha=ha,
          bbox=dict(facecolor=WHITE, edgecolor="none", pad=.5))


def composition(ax, start, end, route):
    x, y = start
    ax.add_patch(Polygon([(x, y), (x - .15, y - .20), (x, y - .40), (x + .15, y - .20)],
                         closed=True, facecolor=NAVY, edgecolor=NAVY, lw=.8, zorder=5))
    pts = [(x, y - .40)] + route + [end]
    for a, b in zip(pts[:-1], pts[1:]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=NAVY, lw=1.0, zorder=2)


def aggregation(ax, start, end, route):
    x, y = end
    # 空心菱形在“告警日志”一端，向下伸出，不进入类框
    ax.add_patch(Polygon([(x, y), (x - .15, y - .20), (x, y - .40), (x + .15, y - .20)],
                         closed=True, facecolor=WHITE, edgecolor=NAVY, lw=1.0, zorder=5))
    pts = [start] + route + [(x, y - .40)]
    for a, b in zip(pts[:-1], pts[1:]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=NAVY, lw=1.0, zorder=2)


def build():
    fig, ax = plt.subplots(figsize=(16, 10.6667), dpi=300)
    setup(ax)

    # 面板
    ax.add_patch(Rectangle((.3, 6.9), 15.4, 2.65, facecolor="#F8FBFF",
                           edgecolor="#A8C5E8", lw=1.0, zorder=0))
    _text(ax, .55, 9.26, "服务层", size=11, color=BLUE, ha="left", weight="bold")
    ax.add_patch(Rectangle((.3, 1.8), 15.4, 4.15, facecolor="#F8FCFA",
                           edgecolor="#A9D6CC", lw=1.0, zorder=0))
    _text(ax, .55, 2.05, "领域模型层", size=11, color=TEAL, ha="left", weight="bold")

    sc = [2.15, 5.05, 7.95, 10.85, 13.75]
    sw = 2.55
    services = [
        ("数据服务", "«服务»", [
            "+ 读取数据集()", "+ 校验数据集()", "+ 划分数据集()", "+ 生成数据报告()"
        ], BLUE_HDR, BLUE),
        ("模型服务", "«服务»", [
            "+ 训练模型()", "+ 预测概率()", "+ 评估模型()", "+ 保存/加载模型()"
        ], BLUE_HDR, BLUE),
        ("网络仿真器", "«服务»", [
            "+ 构建节点()", "+ 仿真数据()", "+ 统计结果()"
        ], PURPLE_HDR, PURPLE),
        ("告警服务", "«服务»", [
            "+ 校准阈值()", "+ 评估单样本()", "+ 批量评估()"
        ], ORANGE_HDR, ORANGE),
        ("监测页面", "«服务»", [
            "+ 渲染概览()", "+ 渲染监测()"
        ], BLUE_HDR, BLUE),
    ]
    for x, (name, st, ops, fc, ec) in zip(sc, services):
        class_box(ax, x - sw / 2, 7.3, sw, 1.6, name, st, [], ops, fc, ec)

    dc = [1.525, 3.675, 5.825, 7.975, 10.125, 12.275, 14.425]
    dw = 1.95
    dh = [1.90, 2.25, 1.70, 1.90, 2.45, 2.90, 2.65]
    domains = [
        ("数据划分结果", "«数据类»", [
            "+ 训练集: DataFrame", "+ 验证集: DataFrame", "+ 测试集: DataFrame", "+ 随机种子: int"
        ], []),
        ("训练模型", "«数据类»", [
            "- 模型: LGBMClassifier", "+ 特征: list[str]", "+ 类别: list[str]",
            "+ 训练时间: datetime", "+ 参数: dict", "+ 数据摘要: dict"
        ], []),
        ("传感节点", "«数据类»", [
            "+ 节点编号: str", "+ 节点名称: str", "+ 特征: tuple[str, ...]"
        ], []),
        ("仿真结果", "«数据类»", [
            "+ 合并数据: DataFrame", "+ 数据包日志: DataFrame", "+ 统计数据: dict", "+ 配置: dict"
        ], []),
        ("告警规则", "«数据类»", [
            "+ 编号: str", "+ 字段: str", "+ 运算符: str", "+ 阈值: float",
            "+ 严重度: int", "+ 标签: str", "+ 说明: str"
        ], []),
        ("评估结果", "«数据类»", [
            "+ 风险评分: float", "+ 模型等级: int", "+ 规则等级: int",
            "+ 等级: int", "+ 等级标签: str", "+ 原因: list[str]",
            "+ 触发规则: list[dict]", "+ 不可用规则: list[dict]", "+ 缺失特征: list[str]",
            "+ 完整度: float"
        ], []),
        ("告警日志", "«实体»", [
            "- 文件路径: Path", "+ 列定义: list[str]"
        ], ["+ 追加记录()", "+ 读取/筛选()", "+ 导出日志()"]),
    ]
    for x, h, (name, st, fields, ops) in zip(dc, dh, domains):
        class_box(ax, x - dw / 2, 5.3 - h, dw, h, name, st, fields, ops, TEAL_HDR, TEAL)

    # 依赖：全部从服务底边出发，经两层间通道，进入领域类顶边
    path_arrow(ax, [(2.15, 7.3), (2.15, 6.45), (1.525, 6.45), (1.525, 5.3)])
    _label(ax, 1.65, 6.58, "«创建»", ha="left")

    path_arrow(ax, [(5.05, 7.3), (5.05, 6.45), (3.675, 6.45), (3.675, 5.3)])
    _label(ax, 3.80, 6.58, "«创建»", ha="left")

    composition(ax, (7.95, 7.3), (5.825, 5.3),
                [(7.95, 6.55), (5.825, 6.55)])
    _label(ax, 8.08, 6.95, "1", ha="left")
    _label(ax, 5.94, 5.42, "1 .. 4", ha="left")

    path_arrow(ax, [(10.85, 7.3), (10.85, 6.55), (10.125, 6.55), (10.125, 5.3)])
    _label(ax, 10.97, 6.67, "«使用»", ha="left")

    path_arrow(ax, [(10.85, 7.3), (10.85, 6.05), (12.275, 6.05), (12.275, 5.3)])
    _label(ax, 12.02, 6.16, "«创建»", ha="left")

    path_arrow(ax, [(13.75, 7.3), (13.75, 6.45), (14.425, 6.45), (14.425, 5.3)])
    _label(ax, 13.87, 6.58, "读取/导出", ha="left", size=4.8)

    # 聚合：评估结果 -> 告警日志（空心菱形在日志端）
    aggregation(ax, (12.275, 2.40), (14.425, 2.65),
                [(12.275, 2.20), (14.425, 2.20)])
    _label(ax, 13.15, 2.35, "记录 0 .. *")

    # 图例
    ax.add_patch(FancyBboxPatch((.35, .22), 15.3, .62, boxstyle="round,pad=.01,rounding_size=.05",
                                facecolor=WHITE, edgecolor="#8EA3C6", lw=.8,
                                linestyle=(0, (4, 3)), zorder=1))
    _text(ax, .58, .53, "关系图例：", size=6.4, color=NAVY, ha="left", weight="bold")
    _text(ax, 1.95, .53, "+ 公共    - 私有", size=5.6, color=DARK, ha="left")
    _text(ax, 5.05, .53, "«服务» 服务类", size=5.6, color=DARK, ha="left")
    # 组合：实心菱形 + 实线
    ax.plot([7.81, 8.15], [.53, .53], color=NAVY, lw=1.0)
    ax.add_patch(Polygon([(7.55, .53), (7.68, .62), (7.81, .53), (7.68, .44)],
                         closed=True, facecolor=NAVY, edgecolor=NAVY, lw=.8))
    _text(ax, 8.25, .53, "组合", size=5.6, color=DARK, ha="left")

    # 聚合：空心菱形 + 实线
    ax.plot([9.51, 9.85], [.53, .53], color=NAVY, lw=1.0)
    ax.add_patch(Polygon([(9.25, .53), (9.38, .62), (9.51, .53), (9.38, .44)],
                         closed=True, facecolor=WHITE, edgecolor=NAVY, lw=.9))
    _text(ax, 9.95, .53, "聚合", size=5.6, color=DARK, ha="left")
    ax.plot([11.5, 12.1], [.53, .53], color=GREY, lw=.9, linestyle=(0, (3, 2)))
    ax.add_patch(FancyArrowPatch((11.9, .53), (12.1, .53), arrowstyle="->",
                                 mutation_scale=7, color=GREY, lw=.9, linestyle=(0, (3, 2))))
    _text(ax, 12.2, .53, "依赖", size=5.6, color=DARK, ha="left")

    fig.subplots_adjust(left=.015, right=.99, top=.99, bottom=.01)
    for ext, kw in (("png", dict(dpi=300, facecolor=WHITE)),
                    ("svg", dict(facecolor=WHITE)),
                    ("pdf", dict(facecolor=WHITE))):
        fig.savefig(OUT / f"04_系统UML类图_规范版.{ext}", **kw)
    plt.close(fig)


if __name__ == "__main__":
    build()
    print("生成完成：")
    for ext in ("png", "svg", "pdf"):
        print(OUT / f"04_系统UML类图_规范版.{ext}")
