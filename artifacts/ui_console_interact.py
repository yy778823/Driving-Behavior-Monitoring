"""临时验证：控制台与数据/模型页的按钮交互。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pylibs"))

from streamlit.testing.v1 import AppTest  # noqa: E402


def run(name: str, path: Path) -> AppTest:
    at = AppTest.from_file(str(path), default_timeout=180)
    at.run()
    print(f"[{name}] run exceptions={[str(e.value) for e in at.exception]}")
    return at


console = run("console", ROOT / "ui" / "page_console.py")
print("  buttons:", [b.label for b in console.button])
# 暂停应翻转引擎状态且不报错
console.button(key="console_pause").click().run()
print("  after pause exceptions:", [str(e.value) for e in console.exception])
print("  pause label now:", [b.label for b in console.button if b.key == "console_pause"])

# 重置
console.button(key="console_reset").click().run()
print("  after reset exceptions:", [str(e.value) for e in console.exception])

data_model = run("data-model", ROOT / "ui" / "page_data_model.py")
print("  tabs:", [t.label for t in data_model.tabs])
# 已有模型时点训练应弹二次确认
buttons = [b for b in data_model.button if "训练" in b.label]
print("  train buttons:", [b.label for b in buttons])
if buttons:
    buttons[0].click().run()
    print("  after train-click exceptions:", [str(e.value) for e in data_model.exception])
    print("  buttons now:", [b.label for b in data_model.button])
