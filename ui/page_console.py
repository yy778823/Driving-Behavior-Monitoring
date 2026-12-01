"""实时驾驶控制台：闭环车辆仿真 + 逐帧 LightGBM 推理 + WSN 丢包 + 三级告警。"""

from __future__ import annotations

import html
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.alerts import LEVEL_LABELS
from src.config import load_config
from src.model import MODEL_FILENAME
from src.realtime import FEATURES, PEDAL_LABELS, ConsoleFrame, RealtimeEngine
from src.services import AlertService
from ui.common import (
    active_dataset_path,
    apply_css,
    data_source_label,
    dataset_bundle,
    get_config,
    get_paths,
    get_thresholds,
    model_state,
    render_sidebar,
    topbar,
    page_header,
)

CONSOLE_CSS = """
<style>
[data-testid="stVerticalBlock"]{ gap:.34rem !important; }
[data-testid="stExpander"]{ margin:0 !important; }
.vpanel{ border:1px solid var(--line); border-radius:12px; padding:10px 12px;
  background:linear-gradient(180deg, rgba(13,30,55,.88), rgba(8,19,36,.92)); margin-bottom:6px; }
.vhead{ display:flex; justify-content:space-between; align-items:baseline; margin-bottom:6px; }
.vhead h4{ margin:0; font-size:.95rem; color:#eaf6ff; }
.vhead span{ color:var(--faint); font-size:.64rem; white-space:nowrap; }
.vbody{ display:grid; grid-template-columns:clamp(150px,12vw,208px) 1fr; gap:12px; align-items:center; }
.gauge-wrap{ position:relative; width:clamp(150px,12vw,208px); height:clamp(150px,12vw,208px); }
.gauge-svg{ width:clamp(150px,12vw,208px); height:clamp(150px,12vw,208px); display:block; }
.g-track{ fill:none; stroke:rgba(148,233,255,.10); stroke-width:14; }
.g-fill{ fill:none; stroke-width:14; stroke-linecap:round;
  transform:rotate(-90deg); transform-origin:110px 110px; }
.g-num{ fill:#f2f9ff; font-size:clamp(34px,2.9vw,52px); font-weight:800; text-anchor:middle;
  font-variant-numeric:tabular-nums; }
.g-unit{ fill:#8aa4c8; font-size:13px; text-anchor:middle; }
.g-label{ fill:#5f7899; font-size:12px; text-anchor:middle; }
.groups{ display:grid; grid-template-columns:repeat(2,minmax(0,212px)); gap:9px 18px;
  justify-content:space-evenly; }
.gcard{ background:rgba(9,22,42,.72); border:1px solid rgba(56,189,248,.16);
  border-radius:11px; padding:9px 11px; min-width:0; }
.gcard h5{ margin:0 0 5px; font-size:clamp(.78rem,.8vw,.95rem); color:#cfe8ff; font-weight:700;
  white-space:nowrap; }
.gcard h5 b{ color:var(--cyan); margin-right:5px; }
.grow{ display:flex; justify-content:flex-start; gap:9px; font-size:clamp(.76rem,.78vw,.92rem);
  padding:4px 0; border-bottom:1px dashed rgba(56,189,248,.08); white-space:nowrap; }
.grow:last-child{ border-bottom:0; }
.grow .k{ color:#8aa4c8; min-width:5em; }
.grow .v{ color:#e2efff; font-variant-numeric:tabular-nums; }
.trend-panel{ border:1px solid var(--line); border-radius:12px; padding:10px 12px;
  background:linear-gradient(180deg, rgba(13,30,55,.88), rgba(8,19,36,.92)); }
.trend-head{ display:flex; justify-content:space-between; color:#eaf6ff; font-size:.9rem;
  font-weight:700; margin-bottom:6px; }
.trend-head span{ color:var(--faint); font-size:.7rem; font-weight:400; }
.trend-svg{ width:100%; height:auto; display:block; }
.trend-legend{ display:flex; flex-wrap:wrap; gap:6px 14px; color:var(--faint); font-size:.66rem; padding-top:4px; }
.ev-wrap{ max-height:118px; overflow-y:auto; }\n.trend-legend i{ display:inline-block; width:14px; height:2px; margin-right:5px; vertical-align:middle; }
.risk-head{ display:flex; justify-content:space-between; align-items:baseline; margin-bottom:6px; gap:6px; flex-wrap:wrap; }
.risk-head h4{ margin:0; font-size:.95rem; color:#eaf6ff; white-space:nowrap; }
.risk-head span{ color:var(--faint); font-size:clamp(.56rem,.6vw,.7rem); }
.risk-badge{ display:inline-flex; align-items:center; gap:6px; padding:4px 11px;
  border-radius:999px; font-size:.76rem; font-weight:800; margin-bottom:6px; }
.risk-num{ font-size:2.0rem; font-weight:800; color:#f2f9ff; line-height:1.1;
  font-variant-numeric:tabular-nums; }
.risk-sub{ color:var(--faint); font-size:.7rem; margin-bottom:8px; }
.risk-track{ height:7px; background:rgba(148,233,255,.10); border-radius:99px; overflow:hidden; }
.risk-fill{ height:7px; border-radius:99px; }
.risk-scale{ display:flex; justify-content:space-between; color:var(--faint); font-size:.65rem;
  margin:3px 0 10px; }
.prob-row{ margin:7px 0; }
.prob-top{ display:flex; justify-content:space-between; font-size:.76rem; color:#b9d2ef; }
.prob-top b{ color:#f2f9ff; font-variant-numeric:tabular-nums; }
.prob-track{ height:6px; background:rgba(148,233,255,.10); border-radius:99px; margin-top:3px;
  overflow:hidden; }
.prob-fill{ height:6px; border-radius:99px; }
.ood-note{margin:6px 0 4px;padding:6px 9px;border-left:2px solid #ffb020;
  background:rgba(255,176,32,.08);color:#ffcf7a;font-size:.68rem;line-height:1.45;border-radius:0 8px 8px 0;}
.pred-pill{ display:inline-block; margin-top:8px; padding:4px 12px; border-radius:8px;
  border:1px solid rgba(34,211,238,.35); color:#bdf4ff; font-size:.78rem; background:rgba(34,211,238,.08); }
.reasons{ margin-top:6px; }
.reason-line{ font-size:.74rem; color:#cfe0f5; padding:5px 8px; border-left:2px solid rgba(255,176,32,.6);
  background:rgba(255,176,32,.06); border-radius:0 6px 6px 0; margin:4px 0; line-height:1.4; }
.link-panel{ border:1px solid var(--line); border-radius:12px; padding:10px 12px;
  background:linear-gradient(180deg, rgba(13,30,55,.88), rgba(8,19,36,.92)); margin-top:10px; }
.tiles{ display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin:8px 0; }
.tile{ background:rgba(9,22,42,.72); border:1px solid rgba(56,189,248,.16); border-radius:10px;
  padding:8px 6px; text-align:center; min-width:0; }
.tile .v{ font-size:1.0rem; font-weight:800; color:#eaf6ff; font-variant-numeric:tabular-nums;
  white-space:nowrap; }
.tile .k{ font-size:.6rem; color:var(--faint); margin-top:2px; white-space:nowrap; }
.miss-line{ font-size:.7rem; color:var(--faint); line-height:1.45; }
@media (max-height:1000px){
  .vpanel,.trend-panel,.link-panel{ padding:7px 10px; }
  .risk-num{ font-size:1.66rem; }
  .gcard{ padding:7px 9px; }
  .reason-line{ padding:3px 7px; font-size:.7rem; margin:3px 0; }
  .tile{ padding:6px 4px; }
  .trend-head{ margin-bottom:2px; }
}
@media (max-width:1320px){
  [data-testid="stColumn"]{ min-width:0 !important; }
  .vbody{ grid-template-columns:128px 1fr !important; gap:8px !important; }
  .gauge-svg{ width:128px !important; height:128px !important; }
  .g-num{ font-size:1.55rem !important; }
  .groups{ grid-template-columns:repeat(2,minmax(0,168px)) !important; gap:7px !important; }
  .gcard{ padding:7px 9px !important; }
  .gcard h5{ font-size:.8rem !important; }
  .grow{ font-size:.78rem !important; gap:6px !important; }
  .grow .k{ min-width:4.8em !important; }
  .vpanel,.trend-panel,.link-panel{ padding:8px 10px !important; }
  .risk-num{ font-size:1.6rem !important; }
  .tile .v{ font-size:.86rem !important; }
}
</style>
"""


def _engine() -> RealtimeEngine:
    cfg = get_config()
    paths = get_paths()
    model_path = Path(paths["model_dir"]) / MODEL_FILENAME
    mtime = model_path.stat().st_mtime if model_path.exists() else 0.0
    engine = st.session_state.get("_console_engine")
    if engine is None or getattr(engine, "model_mtime", 0.0) != mtime:
        engine = RealtimeEngine(cfg, paths)
        engine.model_mtime = mtime
        st.session_state["_console_engine"] = engine
    return engine


def _gauge_svg(speed: float, level: int) -> str:
    pct = min(max(speed / 140.0, 0.0), 1.0)
    dash = 502.65 * pct
    color = {0: "#22d3ee", 1: "#ffb020", 2: "#ff5c6c", 3: "#ff5c6c"}[int(level)]
    return f"""
    <svg viewBox="0 0 220 220" class="gauge-svg">
      <circle cx="110" cy="110" r="80" class="g-track"/>
      <circle cx="110" cy="110" r="80" class="g-fill"
        style="stroke:{color};stroke-dasharray:{dash:.1f} 502.65;
               filter:drop-shadow(0 0 6px {color})"/>
      <text x="110" y="118" class="g-num">{speed:.0f}</text>
      <text x="110" y="138" class="g-unit">km/h</text>
      <text x="110" y="156" class="g-label">当前车速</text>
    </svg>"""


def _group_cards(frame: ConsoleFrame) -> str:
    s = frame.state
    groups = [
        ("N1", "车辆运动", [
            ("车速", f"{s.speed_kmph:.0f} km/h"),
            ("纵向加速度", f"{s.accel_x:+.1f} m/s²"),
            ("横向加速度", f"{s.accel_y:.2f} m/s²"),
        ]),
        ("N2", "驾驶操作", [
            ("油门", f"{s.throttle:.0f}%"),
            ("制动压力", f"{s.brake_pressure:.0f}%"),
            ("方向盘", f"{s.steering_angle:.0f}°"),
        ]),
        ("N3", "道路关系", [
            ("车道偏移", f"{s.lane_deviation:.2f} m"),
            ("跟车距离", f"{s.headway_distance:.0f} m"),
        ]),
        ("N4", "驾驶状态", [
            ("手机使用", "使用中" if s.phone_usage else "未使用"),
            ("反应时间", f"{s.reaction_time:.2f} s"),
        ]),
    ]
    cards = []
    for nid, name, rows in groups:
        inner = "".join(
            f'<div class="grow"><span class="k">{html.escape(k)}</span>'
            f'<span class="v">{html.escape(v)}</span></div>'
            for k, v in rows
        )
        cards.append(
            f'<div class="gcard"><h5><b>{nid}</b>{html.escape(name)}</h5>{inner}</div>'
        )
    return '<div class="groups">' + "".join(cards) + "</div>"


def _trend_svg(engine: RealtimeEngine) -> str:
    history = list(engine.history)
    width, height = 620, 158
    pad_x, pad_y = 30, 8
    if len(history) < 2:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="trend-svg">'
            f'<text x="{width/2}" y="{height/2}" fill="#5f7899" font-size="12" '
            'text-anchor="middle">等待更多数据…</text></svg>'
        )
    n = len(history)

    def x_at(i: int) -> float:
        return pad_x + (width - pad_x - pad_y) * i / max(n - 1, 1)

    def y_speed(v: float) -> float:
        return height - pad_y - (height - 2 * pad_y) * min(max(v / 140.0, 0.0), 1.0)

    def y_risk(v: float) -> float:
        return height - pad_y - (height - 2 * pad_y) * min(max(v, 0.0), 1.0)

    speed_pts = " ".join(f"{x_at(i):.1f},{y_speed(h['speed']):.1f}" for i, h in enumerate(history))
    risk_pts = " ".join(f"{x_at(i):.1f},{y_risk(h['risk']):.1f}" for i, h in enumerate(history))
    grid = "".join(
        f'<line x1="{pad_x}" y1="{y_speed(v):.1f}" x2="{width-pad_y}" y2="{y_speed(v):.1f}" '
        f'stroke="rgba(56,189,248,.10)" stroke-width="1"/>'
        f'<text x="2" y="{y_speed(v):.1f}" fill="#5f7899" font-size="10" '
        f'dominant-baseline="middle">{v}</text>'
        for v in (0, 35, 70, 105, 140)
    )
    thresholds = "".join(
        f'<line x1="{pad_x}" y1="{y_risk(t):.1f}" x2="{width-pad_y}" y2="{y_risk(t):.1f}" '
        f'stroke="rgba(255,176,32,.35)" stroke-width="1" stroke-dasharray="4 5"/>'
        for t in (0.4, 0.6, 0.8)
    )
    return f"""
    <svg viewBox="0 0 {width} {height}" class="trend-svg">
      {grid}{thresholds}
      <polyline points="{speed_pts}" fill="none" stroke="#22d3ee" stroke-width="2"
        style="filter:drop-shadow(0 0 4px rgba(34,211,238,.55))"/>
      <polyline points="{risk_pts}" fill="none" stroke="#ff7a45" stroke-width="2"
        stroke-dasharray="5 4"/>
    </svg>"""


_FEATURE_CN = {
    "speed_kmph": "车速",
    "accel_x": "纵向加速度",
    "accel_y": "横向加速度",
    "brake_pressure": "制动压力",
    "steering_angle": "方向盘",
    "throttle": "油门",
    "lane_deviation": "车道偏移",
    "phone_usage": "手机使用",
    "headway_distance": "跟车距离",
    "reaction_time": "反应时间",
}


def _risk_panel(frame: ConsoleFrame, thresholds: dict, ood: list | None = None) -> str:
    level = int(frame.level)
    tone = {0: "#2dd4bf", 1: "#ffb020", 2: "#ff5c6c", 3: "#ff5c6c"}[level]
    bg = {
        0: "rgba(45,212,191,.10)",
        1: "rgba(255,176,32,.10)",
        2: "rgba(255,92,108,.10)",
        3: "rgba(255,92,108,.16)",
    }[level]
    risk = frame.risk_score
    probs = [
        ("P(Safe)", frame.p_safe, "#2dd4bf"),
        ("P(Aggressive)", frame.p_aggressive, "#ffb020"),
        ("P(Distracted)", frame.p_distracted, "#ff5c6c"),
    ]
    prob_html = "".join(
        f'<div class="prob-row"><div class="prob-top"><span>{name}</span>'
        f'<b>{value*100:.1f}%</b></div>'
        f'<div class="prob-track"><div class="prob-fill" style="width:{value*100:.1f}%;'
        f'background:{color}"></div></div></div>'
        for name, value, color in probs
    )
    reasons = "".join(
        f'<div class="reason-line">{html.escape(str(reason))}</div>'
        for reason in frame.reasons[:3]
    ) or '<div class="reason-line">本轮未触发模型阈值或规则。</div>'
    ood_html = ""
    if ood:
        items = "、".join(
            f"{_FEATURE_CN.get(name, name)} {value:.1f} 超出数据范围 [{lo:.1f}, {hi:.1f}]"
            for name, value, lo, hi in ood[:2]
        )
        ood_html = (
            '<div class="ood-note">⚠ 输入超出数据范围：'
            f"{html.escape(items)}；模型置信度不可靠，请以规则告警为准。</div>"
        )
    return f"""
    <div class="risk-panel" style="border:1px solid var(--line);border-radius:14px;
      padding:14px 16px;background:linear-gradient(180deg, rgba(13,30,55,.88), rgba(8,19,36,.92));">
      <div class="risk-head"><h4>风险与告警</h4><span>R = P(Agg) + P(Dist)</span></div>
      <div class="risk-badge" style="color:{tone};background:{bg};border:1px solid {tone}55">
        {html.escape(frame.level_label)} · L{level}</div>
      <div class="risk-num">{risk:.3f}</div>
      <div class="risk-sub">风险评分 · 分数越高越危险</div>
      <div class="risk-track"><div class="risk-fill" style="width:{min(risk,1)*100:.1f}%;
        background:{tone};box-shadow:0 0 10px {tone}"></div></div>
      <div class="risk-scale"><span>0</span><span>{thresholds['level1']:.2f}</span>
        <span>{thresholds['level2']:.2f}</span><span>{thresholds['level3']:.2f}</span></div>
      {prob_html}
      <div class="pred-pill">模型类别 · {html.escape(frame.predicted_label)}</div>
      {ood_html}
      <div class="reasons">{reasons}</div>
    </div>"""


def _link_panel(frame: ConsoleFrame) -> str:
    missing = "、".join(frame.missing_features) if frame.missing_features else "无"
    if frame.missing_features:
        missing_html = "".join(
            f'<span class="chip warn">{html.escape(name)}</span>'
            for name in frame.missing_features
        )
    else:
        missing_html = '<span class="chip done">全部到达</span>'
    return f"""
    <div class="link-panel">
      <div class="risk-head"><h4>数据链路</h4><span>四节点单跳</span></div>
      <div class="tiles">
        <div class="tile"><div class="v">{frame.pdr*100:.1f}%</div><div class="k">PDR</div></div>
        <div class="tile"><div class="v">{frame.delay_ms:.1f}<span style="font-size:.6rem"> ms</span></div><div class="k">平均时延</div></div>
        <div class="tile"><div class="v">{frame.complete_rate*100:.0f}%</div><div class="k">完整帧率</div></div>
      </div>
      <div class="miss-line">本帧完整性 <b>{frame.completeness*100:.0f}%</b> · 丢包特征保留 NaN，不回填</div>
      <div class="miss-line" style="margin-top:4px">缺失：{missing_html}</div>
      <div class="miss-line" style="margin-top:6px">丢包 {frame.packets_lost} / 发送 {frame.packets_sent} 包</div>
    </div>"""


def _event_table(events: list[dict]) -> str:
    if not events:
        return (
            '<div class="dtable-wrap ev-wrap"><table class="dtable"><thead><tr>'
            "<th>时间</th><th>等级</th><th>风险</th><th>预测</th><th>原因</th><th>完整性</th>"
            "</tr></thead><tbody><tr><td colspan='6' style='color:#5f7899'>"
            "还没有告警事件。踩下油门把车速推到 100+，或打开手机开关试试。</td></tr></tbody></table></div>"
        )
    rows = []
    for event in reversed(events[-20:]):
        level = int(event["level"])
        color = {0: "#2dd4bf", 1: "#ffb020", 2: "#ff5c6c", 3: "#ff5c6c"}[level]
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(event['time']))}</td>"
            f"<td><span style='color:{color};font-weight:700'>"
            f"{html.escape(str(event['level_label']))}</span></td>"
            f"<td class='num'>{float(event['risk']):.3f}</td>"
            f"<td>{html.escape(str(event['predicted']))}</td>"
            f"<td>{html.escape(str(event['reasons']))}</td>"
            f"<td class='num'>{html.escape(str(event['completeness']))}</td>"
            "</tr>"
        )
    return (
        '<div class="dtable-wrap ev-wrap"><table class="dtable"><thead><tr>'
        "<th>时间</th><th>等级</th><th>风险</th><th>预测</th><th>原因</th><th>完整性</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _history_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _empty_state() -> None:
    page_header(
        "实时驾驶控制台",
        "先准备数据与模型，控制台才有可用的 LightGBM 推理与告警阈值。",
        kicker="REAL-TIME DRIVING CONSOLE",
    )
    st.markdown("")
    cols = st.columns(3)
    steps = [
        ("①", "加载数据", "内置演示数据已就绪，也可以上传自己的 CSV。", "ui/page_data_model.py", "去数据与模型"),
        ("②", "训练模型", "LightGBM 三分类训练，验证集校准三级告警阈值。", "ui/page_data_model.py", "去训练"),
        ("③", "回到控制台", "踩油门 / 开手机，实时看风险评分与告警。", "ui/page_console.py", "刷新控制台"),
    ]
    for col, (num, title, desc, target, label) in zip(cols, steps):
        with col:
            with st.container(border=True):
                st.markdown(f"### {num} {title}")
                st.caption(desc)
                st.page_link(target, label=label)


def main() -> None:
    apply_css()
    st.markdown(CONSOLE_CSS, unsafe_allow_html=True)
    render_sidebar()

    status = model_state()
    if not status.get("exists"):
        _empty_state()
        return

    cfg = get_config()
    paths = get_paths()
    thresholds = get_thresholds()
    bundle = dataset_bundle(required=False) if active_dataset_path().exists() else None
    n_rows = bundle["df"].shape[0] if bundle else 0
    train_ranges = {}
    if bundle is not None:
        range_frame = bundle["df"]
        train_ranges = {
            feature: (float(range_frame[feature].min()), float(range_frame[feature].max()))
            for feature in FEATURES
        }
    version = (status.get("meta") or {}).get("version", "1")
    engine = _engine()
    alert_service = AlertService(cfg, paths)

    meta_main = [
        f"数据 <b>{n_rows:,}</b> 行" if n_rows else "数据未接入",
        f"模型 <b>v{html.escape(str(version))}</b>",
        f"阈值 <b>{thresholds['level1']:.2f} / {thresholds['level2']:.2f} / {thresholds['level3']:.2f}</b>",
        '<span class="live"><span class="dot"></span>实时监测</span>',
    ]
    topbar(meta_main, brand=False)
    page_header(
        "实时驾驶控制台",
        "按住踏板改变车速；每帧四节点丢包仿真 → LightGBM 推理 → 风险评分与三级告警。",
        kicker="REAL-TIME DRIVING CONSOLE",
    )

    @st.fragment(run_every=0.25)
    def live() -> None:
        left, mid, right = st.columns([0.8, 2.35, 1.15], gap="small")

        with left:
            with st.container(border=True):
                st.markdown('<div class="section-title">驾驶输入</div>', unsafe_allow_html=True)
                st.caption("踏板三态：加速 / 滑行（保持车速）/ 刹车")
                pedal = st.pills(
                    "踏板",
                    options=["accelerate", "coast", "brake"],
                    format_func=lambda value: PEDAL_LABELS[value],
                    default="coast",
                    key="console_pedal",
                )
                steering = st.slider("方向盘", -50, 50, 0, 1, key="console_steer")
                headway = st.slider("目标跟车距离", 5, 50, 26, 1, key="console_headway")
                phone = st.toggle("使用手机", key="console_phone")
                loss_pct = st.selectbox(
                    "节点丢包率",
                    options=[0, 5, 10, 20],
                    index=0,
                    format_func=lambda value: f"{value}%",
                    key="console_loss",
                )
                seed = st.number_input("随机种子", 0, 9999, 42, step=1, key="console_seed")
                with st.expander("链路故障（可选）", expanded=False):
                    forced = st.multiselect(
                        "强制丢失节点",
                        options=["N1", "N2", "N3", "N4"],
                        default=[],
                        key="console_forced",
                    )
                b1, b2 = st.columns(2)
                pause = b1.button(
                    "继续" if engine.paused else "暂停",
                    use_container_width=True,
                    key="console_pause",
                )
                reset = b2.button("重置", use_container_width=True, key="console_reset")
                if pause:
                    engine.paused = not engine.paused
                if reset:
                    engine.reset()
                    st.session_state.pop("_console_engine", None)

        c = {
            "pedal": pedal or "coast",
            "steering": steering,
            "headway": headway,
            "phone": bool(phone),
            "loss": int(loss_pct if loss_pct is not None else 0),
            "seed": int(seed),
            "forced": list(forced),
        }
        if not engine.paused:
            frame = engine.step(
                pedal=c["pedal"],
                steering=c["steering"],
                headway_target=c["headway"],
                phone=c["phone"],
                loss_rate=c["loss"] / 100.0,
                seed=c["seed"],
                force_drop_nodes=c["forced"],
            )
        else:
            frame = engine.last_frame
            if frame is None:
                frame = engine.step(
                    pedal=c["pedal"],
                    steering=c["steering"],
                    headway_target=c["headway"],
                    phone=c["phone"],
                    loss_rate=c["loss"] / 100.0,
                    seed=c["seed"],
                    force_drop_nodes=c["forced"],
                )

        with mid:
            st.markdown(
                '<div class="vpanel"><div class="vhead"><h4>车辆状态</h4>'
                "<span>四组传感器节点 · 10 个特征</span></div>"
                f'<div class="vbody">{_gauge_svg(frame.state.speed_kmph, frame.level)}'
                f"{_group_cards(frame)}</div></div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="trend-panel"><div class="trend-head">实时趋势'
                f"<span>最近 {len(engine.history)} 帧 · 4 Hz · tick {engine.tick}</span></div>"
                f"{_trend_svg(engine)}"
                '<div class="trend-legend">'
                '<span><i style="background:#22d3ee"></i>车速</span>'
                '<span><i style="background:#ff7a45"></i>风险 R</span>'
                '<span><i style="background:#ffb020"></i>阈值 L1–L3</span>'
                "</div></div>",
                unsafe_allow_html=True,
            )

        ood = []
        for feature in FEATURES:
            bounds = train_ranges.get(feature)
            if bounds is None:
                continue
            value = float(getattr(frame.state, feature))
            tol = max(1e-6, (bounds[1] - bounds[0]) * 0.001)
            if value < bounds[0] - tol or value > bounds[1] + tol:
                ood.append((feature, value, bounds[0], bounds[1]))

        with right:
            st.markdown(_risk_panel(frame, thresholds, ood), unsafe_allow_html=True)
            st.markdown(_link_panel(frame), unsafe_allow_html=True)

        with st.expander("告警事件与日志", expanded=False):
            bottom_left, bottom_right = st.columns([3.6, 1.0], gap="medium")
            with bottom_left:
                view = st.radio(
                    "告警视图",
                    options=["实时事件", "历史告警"],
                    index=0,
                    horizontal=True,
                    key="console_log_view",
                    label_visibility="collapsed",
                )
            with bottom_right:
                record = st.button("记录本次告警", use_container_width=True, key="console_record")
                if record and engine.last_alert_record is not None:
                    alert_service.append(engine.last_alert_record)
                    st.success("已写入告警日志")
            if view == "历史告警":
                history = _history_frame(alert_service.log_path)
                if history.empty:
                    st.caption("还没有历史告警。先在控制台触发一次，再点“记录本次告警”。")
                else:
                    show = history.tail(50).copy()
                    cols = [
                        c
                        for c in [
                            "sample_id",
                            "alert_label",
                            "risk_score",
                            "predicted_label",
                            "source",
                            "evaluated_at",
                        ]
                        if c in show.columns
                    ]
                    st.dataframe(show[cols], use_container_width=True, hide_index=True, height=140)
            else:
                st.markdown(_event_table(engine.events), unsafe_allow_html=True)

    live()


main()




