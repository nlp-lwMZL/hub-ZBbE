"""
极简 .env 读取（零第三方依赖）。

为什么需要：项目只读 os.getenv，key 得每次启动前手动 export，换终端就丢。
优先级：**环境里已有的变量不被覆盖**（只在缺失时填），
这样 setx / 临时 export 的 key 仍然优先，.env 只当兜底。
"""
import os
from pathlib import Path

ENV_PATH = Path(__file__).parent.parent / ".env"


def load_env(path=None) -> int:
    p = Path(path) if path else ENV_PATH
    if not p.is_file():
        return 0
    filled = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and not os.getenv(k):
            os.environ[k] = v
            filled += 1
    return filled
