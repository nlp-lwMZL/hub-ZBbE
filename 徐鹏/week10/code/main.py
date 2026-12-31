"""
统一入口：在终端里跑一次联网搜索 Agent 问答（等价于 python web_agent/main.py）。

用法：
  python main.py "杭州今天天气怎么样？"
  python main.py "DeepSeek 最近发布了什么新模型？"
  python main.py --list-tools
  python main.py "..." --json
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_agent.main import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
