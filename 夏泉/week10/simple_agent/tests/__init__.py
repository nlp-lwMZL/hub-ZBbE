"""测试包。

src 布局：把 ``src/`` 加进 ``sys.path``，这样 ``from calculator import ...``
在 ``python -m unittest discover -s tests -t .`` 下就能直接找到包，
不装包、不设 PYTHONPATH 也能跑。
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
