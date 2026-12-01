"""Streamlit 页面共享的数据、模型、告警阈值与界面组件。

主题：深色科技风 —— 深藏青底、青色高亮、半透明面板；红色只用于告警/危险。
"""

from __future__ import annotations

import copy
import hashlib
import html
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alerts import LEVEL_COLORS, LEVEL_LABELS  # noqa: E402
from src.config import get_paths as build_paths  # noqa: E402
from src.config import load_config, resolve_path  # noqa: E402
from src.data import DataValidationError, validate_dataset  # noqa: E402
from src.model import MODEL_FILENAME  # noqa: E402
from src.model import load_model as load_trained_model  # noqa: E402
from src.services import AlertService, DataService, ModelService  # noqa: E402

STATE_DATA_PATH = "active_data_path"
STATE_UPLOAD_HASH = "active_upload_hash"

CSS = """
<style>
:root{
  --bg0:#050b18; --bg1:#071226; --bg2:#0a1830;
  --panel:rgba(10,24,44,.72); --panel-solid:#0b1c34;
  --line:rgba(56,189,248,.20); --line-soft:rgba(56,189,248,.10);
  --ink:#dbeafe; --muted:#8aa4c8; --faint:#5f7899;
  --cyan:#22d3ee; --blue:#3b82f6; --danger:#ff5c6c; --warn:#ffb020; --ok:#2dd4bf;
}
.stApp{
  background:
    radial-gradient(900px 520px at 12% -8%, rgba(34,211,238,.10), transparent 60%),
    radial-gradient(820px 520px at 88% -2%, rgba(59,130,246,.12), transparent 55%),
    var(--bg0);
  color:var(--ink);
}
.stApp::before{
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.55;
  background-image:
    linear-gradient(rgba(56,189,248,.055) 1px, transparent 1px),
    linear-gradient(90deg, rgba(56,189,248,.055) 1px, transparent 1px);
  background-size:46px 46px;
  mask-image:radial-gradient(ellipse at 50% 0%, #000 25%, transparent 78%);
}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"]{ display:none !important; }
[data-testid="stHeader"]{ display:none !important; background:transparent !important; }
[data-testid="stPills"]{ gap:2px !important; }
[data-testid="stPills"] button{ padding:.32rem .55rem !important; min-height:1.7rem !important;
  font-size:.76rem !important; min-width:0 !important; }
.nav-brand{ display:flex; align-items:center; gap:8px; font-weight:800; letter-spacing:.3px;
  color:#eaf6ff; font-size:.92rem; white-space:nowrap; }
.nav-brand .mark{ color:var(--cyan); text-shadow:0 0 12px rgba(34,211,238,.85); }
.block-container{ padding-top:.35rem; padding-bottom:.5rem; padding-left:1rem; padding-right:1rem;
  max-width:100% !important; width:100% !important; position:relative; }

h1,h2,h3,h4,h5{ color:var(--ink) !important; }
p, span, label, .stMarkdown{ color:var(--ink); }
.stCaption, [data-testid="stCaptionContainer"]{ color:var(--muted) !important; }

/* 面板：st.container(border=True) 的深色半透明样式 */
[data-testid="stVerticalBlockBorderWrapper"]{
  background:linear-gradient(180deg, rgba(13,30,55,.88), rgba(8,19,36,.92));
  border:1px solid var(--line) !important; border-radius:14px;
  box-shadow:inset 0 1px 0 rgba(148,233,255,.06), 0 8px 28px rgba(0,0,0,.28);
}

/* 顶部平台条 */
.topbar{ display:flex; align-items:center; justify-content:space-between; gap:10px 14px; flex-wrap:wrap;
  padding:6px 12px; margin:0 0 8px; border:1px solid var(--line); border-radius:12px;
  background:linear-gradient(90deg, rgba(11,28,52,.92), rgba(8,20,38,.72));
  box-shadow:0 0 0 1px rgba(34,211,238,.05), 0 0 26px rgba(34,211,238,.06); }
.topbar.minimal{ border:0; background:none; box-shadow:none; padding:0; margin:2px 0 4px;
  justify-content:flex-end; gap:6px; }
.brand{ display:flex; align-items:center; gap:9px; font-weight:750; letter-spacing:.4px;
  color:#eaf6ff; font-size:clamp(.8rem,.8vw,.95rem); }
.brand .mark{ color:var(--cyan); text-shadow:0 0 12px rgba(34,211,238,.85); font-size:1.05rem; }
.top-meta{ display:inline-flex; align-items:center; gap:6px; margin-left:8px;
  padding:3px 10px; border:1px solid var(--line-soft); border-radius:999px;
  color:var(--muted); font-size:.74rem; background:rgba(7,18,38,.6); }
.top-meta b{ color:var(--ink); font-weight:650; }
.live{ color:var(--cyan); font-weight:700; }
.live .dot{ display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--cyan);
  margin-right:5px; box-shadow:0 0 10px var(--cyan); animation:pulse 1.6s infinite; }
@keyframes pulse{ 0%,100%{opacity:1} 50%{opacity:.35} }

.kicker{ color:var(--cyan); font-size:.72rem; letter-spacing:.28em; font-weight:700;
  text-transform:uppercase; margin:2px 0 6px; }
.page-title h1{ font-size:1.26rem; font-weight:800; color:#f2f9ff; margin:0 0 3px; letter-spacing:-.2px; }
.page-title p{ color:var(--muted); font-size:.8rem; margin:0 0 9px; line-height:1.5; }

.section-title{ font-size:1rem; font-weight:750; color:var(--ink); margin:14px 0 4px; }
.muted{ color:var(--muted); font-size:.83rem; }

.kpi{ background:linear-gradient(180deg, rgba(14,33,60,.9), rgba(9,22,42,.92));
  border:1px solid var(--line); border-radius:12px; padding:13px 15px; min-height:92px;
  box-shadow:inset 0 1px 0 rgba(148,233,255,.05); }
.kpi .label{ color:var(--muted); font-size:.74rem; letter-spacing:.3px; }
.kpi .value{ color:#f2f9ff; font-size:1.42rem; font-weight:750; margin-top:4px; line-height:1.15;
  font-variant-numeric:tabular-nums; }
.kpi .hint{ color:var(--faint); font-size:.72rem; margin-top:4px; }
.kpi.compact .value{ font-size:1.02rem; line-height:1.35; word-break:break-word; }
.kpi.accent{ border-left:3px solid var(--cyan); }
.kpi.warn{ border-left:3px solid var(--warn); }
.kpi.bad{ border-left:3px solid var(--danger); }

.badge{ display:inline-block; padding:5px 12px; border-radius:999px; color:#06101f;
  font-weight:800; font-size:.85rem; }
.chip{ display:inline-block; padding:3px 11px; border-radius:999px; font-size:.76rem; font-weight:600;
  border:1px solid var(--line-soft); margin:2px 4px 2px 0; }
.chip.todo{ color:var(--muted); background:rgba(20,38,64,.7); }
.chip.doing{ color:var(--cyan); background:rgba(34,211,238,.10); border-color:rgba(34,211,238,.35); }
.chip.done{ color:var(--ok); background:rgba(45,212,191,.10); border-color:rgba(45,212,191,.35); }
.chip.danger{ color:var(--danger); background:rgba(255,92,108,.10); border-color:rgba(255,92,108,.4); }
.chip.warn{ color:var(--warn); background:rgba(255,176,32,.10); border-color:rgba(255,176,32,.4); }

.note{ background:rgba(70,45,8,.28); border:1px solid rgba(255,176,32,.35);
  border-left:4px solid var(--warn); padding:10px 14px; border-radius:8px;
  color:#ffd894; font-size:.83rem; line-height:1.5; }
.okbox{ background:rgba(8,60,54,.28); border:1px solid rgba(45,212,191,.35);
  border-left:4px solid var(--ok); padding:10px 14px; border-radius:8px;
  color:#a9f5ea; font-size:.84rem; }
.reason{ background:rgba(10,26,50,.7); border:1px solid var(--line-soft); border-radius:9px;
  padding:9px 12px; margin:5px 0; font-size:.85rem; color:#bcd4f0; }

/* 表格 */
.dtable-wrap{ overflow-x:auto; border:1px solid var(--line); border-radius:10px;
  background:rgba(7,18,36,.72); margin:6px 0 12px; }
.dtable{ border-collapse:collapse; width:100%; font-size:.82rem; }
.dtable thead th{ background:rgba(15,34,62,.95); color:#cfe8ff; font-weight:650; text-align:left;
  padding:8px 12px; border-bottom:1px solid var(--line); white-space:nowrap; }
.dtable tbody td{ padding:7px 12px; border-bottom:1px solid rgba(56,189,248,.08); color:#b9d2ef;
  white-space:nowrap; }
.dtable tbody tr:nth-child(even){ background:rgba(20,42,74,.35); }
.dtable tbody tr:hover{ background:rgba(34,211,238,.07); }
.dtable td.num{ text-align:right; font-variant-numeric:tabular-nums; }

/* 控件与标签 */
.stTabs [data-baseweb="tab-list"]{ gap:6px; border-bottom:1px solid var(--line-soft); }
.stTabs [data-baseweb="tab"]{ color:var(--muted); }
.stTabs [aria-selected="true"]{ color:var(--cyan) !important; }
[data-testid="stMetricValue"]{ color:#f2f9ff; }
[data-testid="stSlider"] [role="slider"]{ background:var(--cyan); box-shadow:0 0 10px rgba(34,211,238,.7); }
.stButton button{ border-radius:9px; border:1px solid var(--line); }
.stButton button[kind="primary"]{ background:linear-gradient(90deg,#0891b2,#2563eb); border:0;
  box-shadow:0 0 16px rgba(34,211,238,.25); }

/* 去浏览器化：隐藏 Streamlit 右上角菜单 / Deploy / 状态 */
#MainMenu{ visibility:hidden !important; }
[data-testid="stToolbar"]{ display:none !important; }
[data-testid="stDecoration"]{ display:none !important; }
[data-testid="stStatusWidget"]{ display:none !important; }
[data-testid="stAppDeployButton"]{ display:none !important; }
</style>
"""


def apply_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _base_config() -> dict[str, Any]:
    return load_config()


def get_config() -> dict[str, Any]:
    cfg = copy.deepcopy(_base_config())
    active = st.session_state.get(STATE_DATA_PATH)
    if active:
        cfg["data"]["csv_path"] = str(active)
    return cfg


def get_paths() -> dict[str, Path]:
    return build_paths(get_config())


def active_dataset_path() -> Path:
    return resolve_path(get_config(), "data.csv_path")


def data_source_label() -> str:
    """区分演示数据与用户上传，避免把模拟数据误当作用户自己的测量。"""
    if st.session_state.get(STATE_DATA_PATH):
        return "用户上传 CSV"
    return "演示数据（项目内置模拟遥测）"


def data_source_chip() -> None:
    label = data_source_label()
    cls = "done" if st.session_state.get(STATE_DATA_PATH) else "todo"
    st.markdown(
        f'<span class="chip {cls}">数据源：{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="正在读取并校验数据集…")
def _dataset_bundle(csv_path: str, mtime: float, target: str) -> dict[str, Any]:
    cfg = load_config()
    cfg["data"]["csv_path"] = csv_path
    loaded = DataService(cfg).bundle(csv_path)
    return {
        "df": loaded.frame,
        "split": loaded.split,
        "report": loaded.report,
        "source": loaded.source,
        "sizes": loaded.sizes,
        "split_seed": loaded.split.seed,
        "mtime": mtime,
    }


@st.cache_data(show_spinner=False)
def _split_bundle(csv_path: str, mtime: float) -> Any:
    cfg = load_config()
    cfg["data"]["csv_path"] = csv_path
    return DataService(cfg).split(DataService(cfg).load(csv_path))


def dataset_bundle(required: bool = True) -> dict[str, Any] | None:
    path = active_dataset_path()
    if not path.exists():
        if required:
            st.error(
                f"找不到数据文件：`{path}`。请把 Kaggle 数据集 CSV 放到 `data/`，"
                "或在页面中上传 CSV。"
            )
            st.stop()
        return None
    try:
        return _dataset_bundle(str(path), path.stat().st_mtime, get_config()["data"]["target"])
    except (DataValidationError, ValueError, FileNotFoundError) as exc:
        if required:
            st.error(f"数据校验失败：{exc}")
            st.stop()
        return None


def get_split():
    path = active_dataset_path()
    return _split_bundle(str(path), path.stat().st_mtime)


@st.cache_resource(show_spinner="正在加载模型…")
def _model_cached(path: str, mtime: float):
    return load_trained_model(path)


def get_model(required: bool = False):
    cfg = get_config()
    path = resolve_path(cfg, "paths.model_dir") / MODEL_FILENAME
    if not path.exists():
        if required:
            st.warning("尚未训练模型。请先到「数据与模型」页训练，或运行 `python scripts/train_model.py`。")
            st.stop()
        return None
    return _model_cached(str(path), path.stat().st_mtime)


def model_state() -> dict[str, Any]:
    return ModelService(get_config()).status()


@st.cache_data(show_spinner=False)
def _thresholds_cached(path: str, mtime: float | None) -> dict[str, Any]:
    cfg = load_config()
    return AlertService(cfg).thresholds()


def get_thresholds() -> dict[str, Any]:
    cfg = get_config()
    path = Path(get_paths()["model_dir"]) / "alert_thresholds.json"
    mtime = path.stat().st_mtime if path.exists() else None
    return _thresholds_cached(str(path), mtime)


def thresholds_source_text(thresholds: dict[str, Any]) -> str:
    if thresholds.get("source") == "validation_calibration":
        return "验证集校准"
    return "后备阈值（尚未校准，请先训练模型）"


def topbar(meta: list[str] | None = None, brand: bool = True) -> None:
    """状态条：可选品牌 + 右侧状态胶囊。"""
    metas = "".join(f'<span class="top-meta">{m}</span>' for m in (meta or []))
    left = (
        '<div class="brand"><span class="mark">◈</span>智能驾驶行为风险监测平台</div>'
        if brand
        else "<div></div>"
    )
    cls = "topbar" if brand else "topbar minimal"
    st.markdown(f'<div class="{cls}">{left}<div>{metas}</div></div>', unsafe_allow_html=True)


NAV_OPTIONS = ["实时控制台", "数据与模型", "实验测试"]


def top_nav() -> str:
    """顶部导航（替代侧栏）：左侧品牌 + 右侧分段切页。"""
    c1, c2 = st.columns([1.2, 3.2], vertical_alignment="center")
    with c1:
        st.markdown(
            '<div class="nav-brand"><span class="mark">◈</span>智能驾驶行为风险监测平台</div>',
            unsafe_allow_html=True,
        )
    with c2:
        choice = st.pills(
            "主导航",
            NAV_OPTIONS,
            default=NAV_OPTIONS[0],
            label_visibility="collapsed",
            key="main_nav",
        )
    return choice or NAV_OPTIONS[0]


def page_header(title: str, subtitle: str, kicker: str = "") -> None:
    # kicker 保留参数以兼容旧调用，但不再渲染，避免英文标题压在中文标题上方。
    st.markdown(
        f'<div class="page-title"><h1>{html.escape(title)}</h1>'
        f"<p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def section(title: str, hint: str = "") -> None:
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if hint:
        st.markdown(f'<div class="muted">{html.escape(hint)}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, hint: str = "", tone: str = "") -> None:
    tone_class = f" {tone}" if tone else ""
    st.markdown(
        f'<div class="kpi{tone_class}"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(str(value))}</div>'
        f'<div class="hint">{html.escape(hint)}</div></div>',
        unsafe_allow_html=True,
    )


def chip(text: str, cls: str = "todo") -> None:
    st.markdown(f'<span class="chip {cls}">{html.escape(text)}</span>', unsafe_allow_html=True)


def html_chip(text: str, cls: str = "todo") -> str:
    return f'<span class="chip {cls}">{html.escape(text)}</span>'


def level_badge(level: int) -> str:
    level = int(level)
    color = LEVEL_COLORS.get(level, "#5f7899")
    return (
        f'<span class="badge" style="background:{color}">'
        f"{html.escape(LEVEL_LABELS.get(level, '未知'))}（L{level}）</span>"
    )


def note(text: str) -> None:
    st.markdown(f'<div class="note">{html.escape(text)}</div>', unsafe_allow_html=True)


def okbox(text: str) -> None:
    st.markdown(f'<div class="okbox">{html.escape(text)}</div>', unsafe_allow_html=True)


def data_table(df: pd.DataFrame, float_fmt: str = "{:.4g}", max_rows: int | None = None) -> None:
    """渲染斑马纹 HTML 表格：数字右对齐、表头浅灰、横向可滚动。"""
    frame = df.reset_index(drop=True)
    if max_rows is not None and len(frame) > max_rows:
        frame = frame.head(max_rows)

    numeric_cols = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]

    def _fmt(value: Any, is_num: bool) -> str:
        if pd.isna(value):
            return "—"
        if is_num and isinstance(value, float):
            try:
                return float_fmt.format(value)
            except (ValueError, TypeError):
                return str(value)
        return str(value)

    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in frame.columns)
    rows: list[str] = []
    for _, row in frame.iterrows():
        cells: list[str] = []
        for c in frame.columns:
            is_num = c in numeric_cols
            cell = _fmt(row[c], is_num)
            cls = ' class="num"' if is_num else ""
            cells.append(f"<td{cls}>{html.escape(cell)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")

    st.markdown(
        '<div class="dtable-wrap"><table class="dtable"><thead><tr>'
        f"{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def render_upload_area() -> None:
    """CSV 上传入口：校验字段与标签，成功后切换为上传数据（全站生效）。"""
    st.markdown('<div class="section-title">上传你自己的 CSV（可选）</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">格式需与内置数据一致（同字段、同标签 Safe/Aggressive/Distracted）。'
        "校验通过后，全站切换为你的数据；不上传则使用内置演示数据。</div>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "选择 CSV 文件",
        type=["csv"],
        key="main_csv_upload",
        help="上传后会校验字段与标签；校验失败不会覆盖当前数据。",
    )
    if uploaded is not None:
        raw = uploaded.getvalue()
        digest = hashlib.sha256(raw).hexdigest()[:10]
        if st.session_state.get(STATE_UPLOAD_HASH) != digest:
            safe_name = Path(uploaded.name).name
            target = ROOT / "data" / "uploads" / f"{digest}_{safe_name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            try:
                cfg = load_config()
                preview = pd.read_csv(target)
                preview.columns = [str(c).strip() for c in preview.columns]
                validate_dataset(preview, cfg)
            except Exception as exc:
                st.error(f"CSV 校验失败：{exc}")
            else:
                st.session_state[STATE_DATA_PATH] = str(target)
                st.session_state[STATE_UPLOAD_HASH] = digest
                st.success(f"已切换到上传数据：{safe_name}")
                st.rerun()

    if st.session_state.get(STATE_DATA_PATH):
        if st.button("↩ 恢复内置演示数据", use_container_width=True):
            st.session_state.pop(STATE_DATA_PATH, None)
            st.session_state.pop(STATE_UPLOAD_HASH, None)
            st.rerun()


def render_sidebar() -> None:
    """导航已移到顶部，侧栏不再使用（保留函数以兼容旧页面调用）。"""
    return


def model_metrics_payload() -> dict[str, Any] | None:
    path = get_paths()["metrics_dir"] / "model_metrics.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def read_experiment_csv(name: str) -> pd.DataFrame | None:
    path = get_paths()["experiments_dir"] / name
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def figure_path(name: str) -> Path:
    return get_paths()["figures_dir"] / name


