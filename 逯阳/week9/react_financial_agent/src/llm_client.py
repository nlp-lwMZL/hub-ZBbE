"""
LLM 客户端与模型名的唯一来源 —— 手写版和 Function Calling 版都从这里取。

为什么要有这个文件：
  原先两个实现各自在模块顶层 `OpenAI(api_key=os.getenv(...))`，
  结果有三处副作用：
    1. 没有 key 时 import 就抛 OpenAIError，每个工具函数里的 try/except
       一次都没机会执行 —— "降级返回错误"的承诺在 import 阶段就破了。
    2. 两版的模型名各自写死，改调试时把一边改成 DeepSeek、忘了改回来，
       于是 evaluate.py 变成"两个模型对比"，结论失去意义。
    3. 客户端在 import 时创建，无法在测试里替换。

现在：客户端懒加载（第一次调用才建），模型名只在这里定义一次。

环境变量：
  DEEPSEEK_API_KEY   必需，LLM 推理用
  AGENT_MODEL        可选，默认 deepseek-v4-flash
  LLM_BASE_URL       可选，默认 https://api.deepseek.com

注意：rag_search 的向量编码不走这里。年报索引由本地 bge-small-zh-v1.5
（512 维）生成，见 tools.py / build_index_bge.py，不需要任何 embedding key。
所以整个项目只需要 DEEPSEEK_API_KEY 一个 key。
"""

import os

from openai import OpenAI

DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"

# 模型名：两版共用，改一处即两版同时生效
MODEL = os.getenv("AGENT_MODEL", DEFAULT_MODEL)

# 单次生成的 token 上限。deepseek-v4-flash 是推理模型，
# reasoning_content 和 content 共用这个预算，给太小会导致 content 为空，
# 所以留得比正文需求宽一些。
MAX_TOKENS = 4096

# 单次请求超时（秒）。SDK 默认 600 秒，对一个 Agent 循环来说太长。
TIMEOUT = 120.0

_client: OpenAI | None = None


def get_client() -> OpenAI:
    """懒加载客户端。缺 key 时抛出的是运行时错误，不是 import 错误。"""
    global _client
    if _client is None:
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError(
                "缺少环境变量 DEEPSEEK_API_KEY。\n"
                "  Windows PowerShell: $env:DEEPSEEK_API_KEY = \"sk-...\"\n"
                "  Git Bash:           export DEEPSEEK_API_KEY=\"sk-...\""
            )
        _client = OpenAI(
            api_key=key,
            base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL),
            timeout=TIMEOUT,
        )
    return _client


def reset_client() -> None:
    """测试用：丢掉缓存的客户端，让下次 get_client() 重新读取环境变量。"""
    global _client
    _client = None
