"""测试环境准备：让 tests 能 import src 布局的包与 scripts 下的独立模块。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "scripts", ROOT / "scripts" / "dataset"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
