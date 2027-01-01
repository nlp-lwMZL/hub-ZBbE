from functools import partial
from pathlib import Path

from .retrieval.index import KnowledgeBase
from .tools.bash import bash
from .tools.calculator import calculate
from .tools.memory import register_memory
from .tools.registry import Registry
from .tools.search import web_search
from .tools.subagent import register_subagent


def build_registry(
    enable_bash: bool, bash_handler=bash, *, deepseek_api_key=""
) -> Registry:
    """组装内置工具并绑定搜索密钥，仅在启用终端权限时注册 Bash。"""
    registry = Registry()
    registry.add_text(
        "calculator",
        "计算算术表达式，支持 + - * / // % ** 和括号",
        "expression",
        calculate,
    )
    registry.add_text(
        "web_search",
        "通过 DeepSeek 联网搜索公开信息，返回标题、链接和摘要",
        "query",
        partial(web_search, api_key=deepseek_api_key),
    )
    registry.add_text(
        "rag_search",
        "检索 docs 下的本地文本、Markdown 和 PDF 知识库，返回相关原文和出处",
        "query",
        KnowledgeBase(Path("docs")).search,
    )
    register_memory(registry)
    register_subagent(registry)
    if enable_bash:
        registry.add_text("bash", "经用户确认后执行 Bash 命令", "command", bash_handler)
    return registry
