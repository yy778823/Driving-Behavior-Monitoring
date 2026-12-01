"""按系统使用流程图风格绘制中文优先版时序图与 UML 类图。

输出：
- 03_驾驶行为监测时序图_中文版.png/svg/pdf
- 04_系统UML类图_中文版.png/svg/pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draw_monitoring_style as base
from draw_monitoring_style import (
    AMBER_FILL, AMBER, BLUE, BLUE_FILL, BLUE_HDR, GRAY, GREEN, GREEN_FILL,
    LIGHT, NAVY, ORANGE, ORANGE_FILL, ORANGE_HDR, PURPLE, PURPLE_FILL,
    PURPLE_HDR, TEAL, TEAL_FILL, TEAL_HDR, WHITE,
    _act, _arrow, _class_box, _composition, _frame, _header, _new_axes,
    _save, _self, _text,
)


def draw_sequence(outdir: Path):
    fig, ax = _new_axes()
    _header(
        ax,
        "图 3  驾驶行为监测与三级告警时序图",
        "UML 2.5 时序图 · 对应监测主链：选择样本 → 可选丢包仿真 → 风险预测 → 风险评分 → 分级告警 → 日志",
        "UML 2.5",
    )

    parts = [
        ("用户", "«参与者»", GREEN_FILL, GREEN, 15),
        ("监测页面", "«边界» 页面交互", BLUE_FILL, BLUE, 38),
        ("网络仿真器", "«服务» 丢包与时延", TEAL_FILL, TEAL, 61),
        ("模型服务", "«服务» 三分类预测", BLUE_FILL, BLUE, 84),
        ("告警服务", "«服务» 评分与分级", ORANGE_FILL, ORANGE, 107),
        ("告警日志", "«实体» 记录存储", PURPLE_FILL, PURPLE, 130),
    ]
    top, h = 82.0, 8.2
    for name, st, fill, edge, cx in parts:
        ax.add_patch(base.FancyBboxPatch(
            (cx - 10.6, top), 21.2, h, boxstyle="round,pad=0,rounding_size=0.9",
            facecolor=fill, edgecolor=edge, lw=1.2, zorder=2,
        ))
        _text(ax, cx, top + 5.3, name, size=7.7, color=NAVY, bold=True)
        _text(ax, cx, top + 2.2, st, size=5.5, color=GRAY)
        ax.plot([cx, cx], [top - 1.0, 11.0], color=GRAY, lw=0.65,
                linestyle=(0, (3, 3)), zorder=1)

    _act(ax, 38, 77.0, 14.0)
    _act(ax, 61, 67.9, 61.2)
    _act(ax, 84, 55.4, 48.8)
    _act(ax, 107, 45.3, 34.3)
    _act(ax, 130, 21.5, 18.3, color=PURPLE_FILL, edge=PURPLE)

    _arrow(ax, 15, 76.6, 37.3, 76.6)
    _text(ax, 25.5, 77.7, "1 进入驾驶行为监测页面", size=5.8, color=GRAY)
    _arrow(ax, 15, 73.2, 37.3, 73.2)
    _text(ax, 25.5, 74.3, "2 选择预测样本", size=5.8, color=GRAY)

    _frame(ax, 24.0, 58.8, 44.0, 11.7, "可选 [启用丢包/故障模拟]")
    _arrow(ax, 38, 67.9, 60.3, 67.9)
    _text(ax, 49.0, 69.0, "3 模拟丢包、时延与节点故障", size=5.6, color=GRAY)
    _self(ax, 61, 64.9, "4 丢包 / 时延 / 故障处理")
    _arrow(ax, 60.3, 61.4, 38, 61.4, dashed=True, filled=False)
    _text(ax, 49.0, 62.5, "5 返回合并特征（缺失保留空值）", size=5.6, color=GRAY)

    _arrow(ax, 38, 55.4, 83.3, 55.4)
    _text(ax, 60.0, 56.5, "6 请求三分类预测", size=5.8, color=GRAY)
    _self(ax, 84, 52.8, "7 按原生缺失值推理")
    _arrow(ax, 83.3, 49.2, 38, 49.2, dashed=True, filled=False)
    _text(ax, 60.0, 50.3, "8 返回三类概率", size=5.8, color=GRAY)

    _arrow(ax, 38, 45.6, 106.3, 45.6)
    _text(ax, 72.0, 46.7, "9 请求风险与告警评估", size=5.8, color=GRAY)
    _self(ax, 107, 42.0, "10 计算风险评分 R")
    _self(ax, 107, 37.8, "11 映射三级阈值并合并规则（L1–L3）")
    _arrow(ax, 106.3, 34.6, 38, 34.6, dashed=True, filled=False)
    _text(ax, 72.0, 35.7, "12 返回评估结果（等级、原因、完整度）", size=5.6, color=GRAY)

    _arrow(ax, 37.3, 31.0, 15, 31.0, dashed=True, filled=False)
    _text(ax, 26.0, 32.1, "13 显示风险评分、等级与原因", size=5.8, color=GRAY)

    _frame(ax, 8.0, 13.0, 129.0, 14.5, "可选 [用户确认写入/导出]")
    _arrow(ax, 15, 25.0, 37.3, 25.0)
    _text(ax, 26.0, 26.1, "14 确认写入 / 导出", size=5.8, color=GRAY)
    _arrow(ax, 38, 21.6, 129.3, 21.6)
    _text(ax, 84.0, 22.7, "15 追加告警记录", size=5.8, color=GRAY)
    _arrow(ax, 129.3, 18.6, 38, 18.6, dashed=True, filled=False)
    _text(ax, 84.0, 19.7, "16 返回写入成功", size=5.8, color=GRAY)
    _arrow(ax, 37.3, 15.4, 15, 15.4, dashed=True, filled=False)
    _text(ax, 26.0, 16.5, "17 导出 / 下载日志", size=5.8, color=GRAY)

    ax.add_patch(base.FancyBboxPatch((5, 3.2), 140, 6.4, boxstyle="round,pad=0,rounding_size=0.8",
                                     facecolor=WHITE, edgecolor=GRAY, lw=0.8,
                                     linestyle=(0, (4, 3)), zorder=1))
    _text(ax, 7.5, 6.4, "图例", size=6.2, color=GRAY, ha="left")
    _arrow(ax, 18, 6.4, 30, 6.4)
    _text(ax, 31.5, 6.4, "同步消息", size=5.8, color=GRAY, ha="left")
    _arrow(ax, 49, 6.4, 61, 6.4, dashed=True, filled=False)
    _text(ax, 62.5, 6.4, "返回消息", size=5.8, color=GRAY, ha="left")
    ax.add_patch(base.Rectangle((80, 5.1), 2.0, 2.6, facecolor=BLUE_FILL,
                                edgecolor=BLUE, lw=0.8, zorder=3))
    _text(ax, 83.0, 6.4, "激活期", size=5.8, color=GRAY, ha="left")
    ax.add_patch(base.Rectangle((99, 4.8), 9, 3.2, facecolor="none", edgecolor=GRAY,
                                lw=0.8, linestyle=(0, (4, 3)), zorder=2))
    _text(ax, 109.0, 6.4, "组合片段（可选）", size=5.8, color=GRAY, ha="left")

    _text(ax, 6, 1.4,
          "说明：网络仿真器为 Python 表格逻辑仿真，不是真实无线硬件或协议测试；"
          "风险评分表示模型对风险行为类别的预测倾向，不代表事故概率。",
          size=5.8, color=GRAY, ha="left")
    return _save(fig, outdir, "03_驾驶行为监测时序图_中文版")



def _class_box_zh(ax, x, y, w, h, name, stereo, attrs, ops, hdr_fill, hdr_edge, body=LIGHT):
    ax.add_patch(base.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.55",
                                     facecolor=body, edgecolor=hdr_edge, lw=1.0, zorder=2))
    ax.add_patch(base.FancyBboxPatch((x, y + h - 4.0), w, 4.0, boxstyle="round,pad=0,rounding_size=0.55",
                                     facecolor=hdr_fill, edgecolor=hdr_edge, lw=1.0, zorder=3))
    _text(ax, x + w / 2, y + h - 1.55, name, size=7.2, color=NAVY, bold=True)
    _text(ax, x + w / 2, y + h - 3.25, stereo, size=5.3, color=GRAY)
    ax.plot([x, x + w], [y + h - 4.0, y + h - 4.0], color=hdr_edge, lw=0.7, zorder=4)
    if attrs:
        _text(ax, x + 0.9, y + h - 4.9, "\n".join(attrs), size=6.0, color=NAVY,
              ha="left", va="top", linespacing=1.28)
    if ops:
        op_top = y + h - 4.0 - max(2.7, len(attrs) * 1.15 + 0.8)
        ax.plot([x, x + w], [op_top, op_top], color=hdr_edge, lw=0.6, zorder=4)
        _text(ax, x + 0.9, op_top - 0.75, "\n".join(ops), size=6.0, color=NAVY,
              ha="left", va="top", linespacing=1.28)


def draw_class(outdir: Path):
    fig, ax = _new_axes()
    _header(
        ax,
        "图 4  系统 UML 类图",
        "UML 2.5 类图 · 服务层与领域模型对应 src/ 实现；只保留代码可验证的组合、聚合与依赖",
        "UML 2.5",
    )

    ax.add_patch(base.FancyBboxPatch((3.5, 64.5), 143, 19.5, boxstyle="round,pad=0,rounding_size=0.9",
                                     facecolor="#F7FBFF", edgecolor="#B9CCE3", lw=0.8, zorder=0))
    _text(ax, 6, 82.4, "服务层", size=7.4, color=BLUE, bold=True, ha="left")
    ax.add_patch(base.FancyBboxPatch((3.5, 13.0), 143, 42.0, boxstyle="round,pad=0,rounding_size=0.9",
                                     facecolor="#F6FBF9", edgecolor="#BCDCD5", lw=0.8, zorder=0))
    ax.add_patch(base.Rectangle((5.6, 51.2), 25.0, 3.3, facecolor="#F6FBF9",
                                edgecolor="none", zorder=5))
    _text(ax, 6, 52.8, "领域模型层", size=7.4, color=TEAL, bold=True, ha="left")

    service = [
        ("数据服务", "«服务» 数据读取", [],
         ["+ 读取数据集()", "+ 校验数据集()", "+ 划分数据集()", "+ 生成数据报告()"], BLUE_HDR, BLUE),
        ("模型服务", "«服务» 训练与预测", [],
         ["+ 训练模型()", "+ 预测概率()", "+ 评估模型()", "+ 保存/加载模型()"], BLUE_HDR, BLUE),
        ("网络仿真器", "«服务» 丢包与时延", [],
         ["+ 构建节点()", "+ 仿真数据()", "+ 统计结果()"], TEAL_HDR, TEAL),
        ("告警服务", "«服务» 评分与分级", [],
         ["+ 校准阈值()", "+ 评估单样本()", "+ 批量评估()"], ORANGE_HDR, ORANGE),
        ("实验服务", "«服务» 实验与清单", [],
         ["+ 运行实验一/二/三()", "+ 运行全部实验()", "+ 写入实验清单()"], PURPLE_HDR, PURPLE),
        ("监测页面", "«服务» 页面与交互", [],
         ["+ 渲染概览()", "+ 渲染监测()", "+ 渲染实验()"], BLUE_HDR, BLUE),
    ]
    sw, sgap = 22.8, 1.5
    for i, (name, st, attrs, ops, hf, he) in enumerate(service):
        _class_box_zh(ax, 4.5 + i * (sw + sgap), 68.0, sw, 12.5, name, st, attrs, ops, hf, he)

    domain = [
        ("数据划分结果", "«数据类» 划分结果",
         ["+ 训练集: 数据表", "+ 验证集: 数据表", "+ 测试集: 数据表", "+ 随机种子: 整数"], []),
        ("训练模型", "«数据类» 模型与元数据",
         ["- 模型: LGBM分类器", "+ 特征: 列表", "+ 类别: 列表",
          "+ 训练时间: 日期", "+ 参数: 字典", "+ 数据摘要: 字典"], []),
        ("传感节点", "«数据类» 虚拟节点",
         ["+ 节点编号: 文本", "+ 节点名称: 文本", "+ 特征: 元组"], []),
        ("仿真结果", "«数据类» 合并与统计",
         ["+ 合并数据: 数据表", "+ 数据包日志: 数据表", "+ 统计数据: 字典", "+ 配置: 字典"], []),
        ("告警规则", "«数据类» 阈值规则",
         ["+ 编号: 文本", "+ 字段: 文本", "+ 运算符: 文本", "+ 阈值: 浮点数",
          "+ 严重度: 整数", "+ 标签: 文本", "+ 说明: 文本"], []),
        ("评估结果", "«数据类» 单样本评估",
         ["+ 风险评分: 浮点数", "+ 模型等级: 整数", "+ 规则等级: 整数",
          "+ 等级: 整数", "+ 等级标签: 文本", "+ 原因: 列表",
          "+ 触发规则: 列表", "+ 不可用规则: 列表",
          "+ 缺失特征: 列表", "+ 完整度: 浮点数"], []),
        ("告警日志", "«实体» 记录存储",
         ["- 文件路径: 路径", "+ 列定义: 列表"],
         ["+ 追加记录()", "+ 读取/筛选()", "+ 导出日志()"]),
    ]
    dw, dgap = 19.0, 1.6
    heights = {"数据划分结果": 14.0, "训练模型": 16.0, "传感节点": 14.0,
               "仿真结果": 14.0, "告警规则": 18.0, "评估结果": 20.0, "告警日志": 18.0}
    for i, (name, st, attrs, ops) in enumerate(domain):
        _class_box_zh(ax, 5.0 + i * (dw + dgap), 20.0, dw, heights[name],
                      name, st, attrs, ops, TEAL_HDR, TEAL)

    _arrow(ax, 15.9, 68.0, 14.5, 34.0, dashed=True, filled=False)
    _text(ax, 10.0, 58.0, "«创建»", size=5.4, color=GRAY, ha="left")
    _arrow(ax, 39.8, 68.0, 32.0, 36.0, dashed=True, filled=False)
    _text(ax, 36.5, 58.0, "«创建»", size=5.4, color=GRAY, ha="left")
    _composition(ax, (63.7, 68.0), (55.0, 34.0))
    _text(ax, 56.3, 36.0, "1 .. 4", size=5.2, color=GRAY, ha="left")
    _arrow(ax, 87.6, 68.0, 78.0, 38.0, dashed=True, filled=False)
    _text(ax, 76.0, 58.0, "«创建»", size=5.4, color=GRAY, ha="left")
    _arrow(ax, 90.0, 68.0, 96.0, 40.0, dashed=True, filled=False)
    _text(ax, 96.0, 58.0, "«创建»", size=5.4, color=GRAY, ha="left")
    _arrow(ax, 136.0, 68.0, 136.0, 38.0, dashed=True, filled=False)
    _text(ax, 130.0, 58.0, "读取 / 导出", size=5.2, color=GRAY, ha="left")

    ax.plot([96.0, 96.0], [20.0, 17.4], color=GRAY, lw=0.9, zorder=1)
    ax.plot([96.0, 136.0], [17.4, 17.4], color=GRAY, lw=0.9, zorder=1)
    ax.plot([136.0, 136.0], [17.4, 20.0], color=GRAY, lw=0.9, zorder=1)
    ax.add_patch(base.Polygon([(136.0, 20.0), (135.0, 21.1), (136.0, 22.2), (137.0, 21.1)],
                              closed=True, facecolor=WHITE, edgecolor=GRAY, lw=0.8, zorder=4))
    _text(ax, 115.0, 16.2, "记录 0..*", size=5.2, color=GRAY)

    ax.add_patch(base.FancyBboxPatch((5, 3.0), 140, 6.0, boxstyle="round,pad=0,rounding_size=0.8",
                                     facecolor=WHITE, edgecolor=GRAY, lw=0.8,
                                     linestyle=(0, (4, 3)), zorder=1))
    _text(ax, 7.5, 6.0, "图例", size=6.0, color=GRAY, ha="left")
    _text(ax, 18, 6.0, "+ 公共    - 私有", size=5.6, color=GRAY, ha="left")
    _text(ax, 50, 6.0, "«服务» 服务类", size=5.6, color=GRAY, ha="left")
    _text(ax, 82, 6.0, "◆— 组合 / ◇— 聚合", size=5.6, color=GRAY, ha="left")
    _text(ax, 118, 6.0, "--> 依赖 / «创建»", size=5.6, color=GRAY, ha="left")

    _text(ax, 6, 1.3,
          "说明：类图按 src/data.py、src/model.py、src/wsn.py、src/alerts.py、src/experiments.py 与 ui/ 页面的实际职责抽象；"
          "网络仿真为表格逻辑仿真，风险评分不是事故概率。",
          size=5.8, color=GRAY, ha="left")
    return _save(fig, outdir, "04_系统UML类图_中文版")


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
