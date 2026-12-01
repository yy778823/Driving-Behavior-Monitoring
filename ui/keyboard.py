"""键盘控制组件：在控制台里捕获 W / S，实现“按住加速、松手滑行”。

Streamlit 原生控件拿不到全局键盘事件，这里用一个极小的自定义组件：
iframe 获得焦点后监听 keydown/keyup，把踏板状态回传给 Python。
"""

from pathlib import Path

import streamlit.components.v1 as components

_DIR = Path(__file__).resolve().parents[1] / "components" / "keyboard"
_pedal_component = components.declare_component("kb_pedal", path=str(_DIR))


def keyboard_pedal(key: str = "kb_pedal"):
    """返回组件最新值：{"pedal": "accelerate|brake|coast", "seq": int} 或 None。"""
    return _pedal_component(key=key, default=None)
