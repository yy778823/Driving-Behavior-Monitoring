"""临时验证：三页 AppTest 渲染与关键按钮。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pylibs"))

from streamlit.testing.v1 import AppTest  # noqa: E402


def check(name: str, path: Path, timeout: int = 120) -> AppTest:
    at = AppTest.from_file(str(path), default_timeout=timeout)
    at.run()
    errors = [str(e.value) for e in at.exception]
    print(f"[{name}] exceptions={len(errors)}")
    for error in errors:
        print("   ", error)
    print(f"[{name}] titles={[t.value for t in at.title]}")
    print(f"[{name}] markdown={len(at.markdown)} buttons={[b.label for b in at.button]}")
    print(f"[{name}] tabs={[t.label for t in at.tabs]}")
    return at


# 1. 完整入口（默认实时控制台）
entry = check("app-entry", ROOT / "app.py")

# 2. 数据与模型
data_model = check("data-model", ROOT / "ui" / "page_data_model.py")

# 3. 实验测试
experiments = check("experiments", ROOT / "ui" / "page_experiments.py")
print("experiments metrics:", [(m.label, m.value) for m in experiments.metric])
