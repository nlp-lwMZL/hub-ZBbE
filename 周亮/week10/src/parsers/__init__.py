"""
导入这个包 = 注册所有 parser。

02_parse.py 里 `import parsers` 一次即可，不需要手工列举。
新增格式时：写好 parsers/xxx.py 后，在这里加一行 import。
"""
from . import base
from .base import Document, Parser, dump_jsonl, load_jsonl, parse_file, register, registered, walk_raw

# ---- 已实现的 parser（新增格式在这里加 import）----
from . import md           # noqa: F401
from . import json_nvd     # noqa: F401
from . import csv_         # noqa: F401
from . import docx         # noqa: F401
from . import pdf_digital  # noqa: F401
from . import pdf_twocol   # noqa: F401
from . import pdf_scan     # noqa: F401
# Day2:
from . import xlsx         # noqa: F401
from . import html         # noqa: F401

__all__ = [
    "base",
    "Document",
    "Parser",
    "register",
    "registered",
    "parse_file",
    "walk_raw",
    "dump_jsonl",
    "load_jsonl",
]
