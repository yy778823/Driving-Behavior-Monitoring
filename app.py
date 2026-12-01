"""驾驶行为监测与分级告警系统：顶部导航 + 三页（控制台 / 数据与模型 / 实验测试）。"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.common import apply_css, top_nav  # noqa: E402

st.set_page_config(
    page_title="驾驶行为监测与分级告警系统",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_css()
page = top_nav()

TARGETS = {
    "实时控制台": "ui/page_console.py",
    "数据与模型": "ui/page_data_model.py",
    "实验测试": "ui/page_experiments.py",
}

# 每次 rerun 都重新执行所选页面（Streamlit 的 import 缓存不会重复执行模块顶层代码）。
runpy.run_path(str(ROOT / TARGETS[page]), run_name="__page__")
