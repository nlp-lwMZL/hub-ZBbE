"""统一的 LLM 客户端（项目 LLM 网关）。

设计原则：
  1. 只依赖 OpenAI 兼容接口，base_url / api_key / model 全部走环境变量；
  2. 客户端懒加载：首次调用时才校验配置、创建连接，导入模块不产生副作用；
  3. 网关差异（额外请求头、思考参数）全部用环境变量注入，不写死在代码里。

职责边界：
- 负责：发请求、解析返回、错误归类、重试、备用模型、计量（tokens / 延迟）。
- 不负责：多轮记忆、ReAct 循环、工具执行、审批、落库 —— 这些属于 harness / worker。

调用时序：
    harness/worker -> chat() -> _create() -> client.chat.completions.create()
                                -> _to_result() -> LLMResult

环境变量：
  LLM_API_KEY            必填。也接受 DEEPSEEK_API_KEY 作为别名
  LLM_BASE_URL           默认 https://api.deepseek.com
  LLM_MODEL              默认 deepseek-flash
  LLM_FALLBACK_MODELS    可选，逗号分隔的备用模型
  LLM_TIMEOUT_S          默认 60，客户端级超时（秒）
  LLM_EXTRA_HEADERS      可选，JSON 字符串，如 '{"X-Key":"..."}'
  LLM_REASONING_EFFORT   可选，如 high；不设则不下发
  LLM_THINKING           可选，如 enabled；不设则不下发
  LLM_DISABLE_THINKING   设为 1 时关闭思考（发送 chat_template_kwargs）
  LLM_MAX_RETRIES        默认 2，同一模型的额外重试次数（不含首次）
"""
import json
import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import openai  # 只用来引用它的异常类型，做错误分类
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

log = logging.getLogger(__name__)

BACKOFF_S = 0.5  # 指数退避基数：0.5s -> 1s -> 2s

# 这些错误码说明“可能是当前模型/通道的问题”，值得换备用模型再试；
# auth / bad_request / config 换模型也没用，直接抛出。
_FALLBACK_CODES = {"timeout", "transport", "rate_limit", "upstream", "not_found"}


class LLMError(Exception):
    """统一错误类型：调用方只需捕获 LLMError，并按 code 决定后续动作。

    code 供 worker 映射成 SSE 的 error 事件（如 timeout -> llm_timeout）。
    retryable 保留给上层判断错误性质，attempts 记录本次失败总共请求了几次。
    """

    def __init__(self, code: str, message: str, *, retryable: bool = False, attempts: int = 0):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.attempts = attempts


@dataclass
class ToolCall:
    """模型请求的一次工具调用。

    arguments_raw 故意保留模型返回的原始 JSON 字符串，不在这一层解析：
    解析失败属于 harness 的执行错误（exec_error），应回填给模型修正，而不是抛给用户。
    """

    id: str
    name: str
    arguments_raw: str


@dataclass
class Usage:
    """一次模型调用的 token 计量，由 worker 落库到 run/step。"""

    tokens_in: int = 0
    tokens_out: int = 0

    @property
    def total(self) -> int:
        return self.tokens_in + self.tokens_out


@dataclass
class LLMResult:
    """一次成功调用的完整结果；失败时不会返回它，而是抛 LLMError。"""

    content: str
    tool_calls: list[ToolCall]
    model: str
    finish_reason: str  # stop / length / tool_calls，harness 据此决定下一步
    usage: Usage
    latency_ms: int
    attempts: int
    reasoning: str | None = None  # 推理模型的思考内容，单独保存，不混进 content


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-flash")


def get_fallback_models() -> list[str]:
    return [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if m.strip()]


def get_max_retries() -> int:
    return int(os.getenv("LLM_MAX_RETRIES", "2"))


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    """懒加载客户端：首次调用时才校验配置、创建连接，进程内复用连接池。

    max_retries=0 关闭 SDK 自带重试，重试只由 chat() 控制，避免两层重试相乘。
    """
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMError("config", "缺少 LLM_API_KEY（或 DEEPSEEK_API_KEY），请在 .env 中配置")

    # 网关要求的额外请求头用 JSON 注入，不硬编码私有环境信息
    extra_headers: dict[str, str] = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMError("config", f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e

    return OpenAI(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        timeout=float(os.getenv("LLM_TIMEOUT_S", "60")),  # 不设超时，worker 可能永久卡在在途请求上
        max_retries=0,
        default_headers=extra_headers or None,
    )


def build_extra_body() -> dict:
    """构造请求的 extra_body：厂商扩展参数全部由环境变量控制，空值即不下发。"""
    if _env_flag("LLM_DISABLE_THINKING"):
        return {"chat_template_kwargs": {"enable_thinking": False}}
    thinking = os.getenv("LLM_THINKING", "").strip()
    if thinking:
        return {"thinking": {"type": thinking}}
    return {}


def _classify(exc: Exception) -> LLMError:
    """把 OpenAI SDK 抛出的各种异常归一成带错误码的 LLMError。

    顺序不能乱：SDK 里子类关系是
    APITimeoutError -> APIConnectionError，NotFoundError -> APIStatusError，
    必须先匹配更具体的异常，否则会被前面的分支吞掉。
    """
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, openai.APITimeoutError):
        return LLMError("timeout", "LLM 请求超时", retryable=True)
    if isinstance(exc, openai.APIConnectionError):
        return LLMError("transport", "无法连接 LLM 服务", retryable=True)
    if isinstance(exc, openai.RateLimitError):
        return LLMError("rate_limit", "LLM 限流", retryable=True)
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return LLMError("auth", "LLM 鉴权失败", retryable=False)
    if isinstance(exc, openai.NotFoundError):
        return LLMError("not_found", "模型或接口不存在", retryable=False)
    if isinstance(exc, openai.BadRequestError):
        return LLMError("bad_request", "LLM 请求参数不合法", retryable=False)
    if isinstance(exc, openai.APIStatusError):
        return LLMError("upstream", f"LLM 返回 HTTP {exc.status_code}", retryable=exc.status_code >= 500)
    return LLMError("unknown", f"LLM 调用异常: {type(exc).__name__}", retryable=False)


def _create(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    temperature: float | None,
    max_tokens: int | None,
    timeout: float | None,
) -> Any:
    """组装请求参数并真正发起一次（不重试的）模型调用。"""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,  # 当前前端契约按事件输出整段结果，不做 token 级流式
    }
    # 可选参数只在调用方传入时才下发，避免向不支持它们的模型传空值
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if timeout is not None:
        kwargs["timeout"] = timeout  # 单次调用超时，覆盖客户端默认值
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    # 厂商扩展参数：通过环境变量控制，空值即关闭
    reasoning_effort = os.getenv("LLM_REASONING_EFFORT", "").strip()
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    extra_body = build_extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body

    resp = client.chat.completions.create(**kwargs)

    # 网关偶发返回 200 但 choices 为空（限流 / 内容审核 / 上游抖动）。
    # 在这里拦成可重试的 upstream 错误，避免后面 _to_result 抛 IndexError。
    if not getattr(resp, "choices", None):
        reason = getattr(resp, "error", None) or "choices 为空（上游未返回候选）"
        raise LLMError("upstream", f"模型返回异常：{reason}", retryable=True)
    return resp


def _to_result(resp: Any, model: str, latency_ms: int, attempts: int) -> LLMResult:
    """把 SDK 原始响应转换成内部统一的 LLMResult。"""
    choice = resp.choices[0]
    msg = choice.message
    # 模型可能一次返回多个工具调用，全部保留顺序
    tool_calls = [
        ToolCall(
            id=tc.id,
            name=tc.function.name,
            arguments_raw=tc.function.arguments or "{}",
        )
        for tc in (msg.tool_calls or [])
    ]
    usage = Usage()
    if resp.usage is not None:
        usage = Usage(
            tokens_in=resp.usage.prompt_tokens or 0,
            tokens_out=resp.usage.completion_tokens or 0,
        )
    return LLMResult(
        content=msg.content or "",
        tool_calls=tool_calls,
        model=getattr(resp, "model", None) or model,
        finish_reason=choice.finish_reason or "",
        usage=usage,
        latency_ms=latency_ms,
        attempts=attempts,
        reasoning=getattr(msg, "reasoning_content", None),  # 思考内容单独保存，不回填进 messages
    )


def chat(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    model: str | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
    timeout: float | None = None,
) -> LLMResult:
    """对外唯一调用入口：带超时、重试、备用模型降级和计量的模型对话。

    temperature 默认 0：评测/演示需要可复现的同一条轨迹；需要其他值时显式传入。
    外层循环是“候选模型”，内层循环是“同一模型重试”：先把主模型的 retry 次数用完，
    再切换备用模型，而不是每次失败立刻换模型。
    """
    client = get_client()
    max_retries = get_max_retries()

    # 调用方显式指定 model 时只用它，不自动降级（评测/对比实验需要固定模型）
    if model:
        candidates = [model]
    else:
        main_model = get_model()
        candidates = [main_model] + [m for m in get_fallback_models() if m != main_model]

    attempts = 0  # 实际发出的请求总数（成功或失败），随结果返回用于排障/计量
    last_err: LLMError | None = None

    for current in candidates:
        for i in range(max_retries + 1):
            attempts += 1
            # monotonic 不受系统时钟调整影响，用来算纯请求耗时
            start = time.monotonic()
            try:
                resp = _create(client, current, messages, tools, temperature, max_tokens, timeout)
                latency_ms = int((time.monotonic() - start) * 1000)
                return _to_result(resp, current, latency_ms, attempts)
            except Exception as exc:
                err = _classify(exc)
                err.attempts = attempts
                last_err = err
                # 只记录模型/次数/错误码，不记录 key 和消息内容
                log.warning(
                    "llm failed model=%s attempt=%d code=%s: %s",
                    current, i + 1, err.code, err.message,
                )
                if not err.retryable:
                    break  # 不可重试错误：立刻结束当前模型的重试
                if i < max_retries:
                    time.sleep(BACKOFF_S * (2 ** i))  # 指数退避，给下游恢复时间

        # 不可重试类错误（auth / bad_request 等）不在 _FALLBACK_CODES 中，直接抛出
        if last_err is not None and last_err.code not in _FALLBACK_CODES:
            raise last_err

    # 所有候选都失败：抛出最后一个错误，附带总尝试次数
    raise last_err or LLMError("config", "没有可用的模型配置")


def assistant_message(result: LLMResult) -> dict[str, Any]:
    """把模型返回的 assistant 消息转成可追加回 messages 的字典。

    工具调用协议要求：下一次请求的 messages 里必须先原样带上这条
    assistant(tool_calls)，再跟对应的 role=tool 结果，模型才知道在回应哪次调用。
    """
    msg: dict[str, Any] = {"role": "assistant", "content": result.content}
    if result.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments_raw},
            }
            for tc in result.tool_calls
        ]
    return msg


def ask(question: str, system: str = "你是一个性能测试数据分析助手。") -> str:
    """最简单的问答入口，适合命令行验证。"""
    result = chat([
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ])
    return result.content


if __name__ == "__main__":
    # 快速自测：python -m agent_lab.common.llm "TPS 和 RT 的区别？"
    import sys

    q = " ".join(sys.argv[1:]).strip() or "用一句话解释 TPS 和 RT 的区别"
    r = chat([{"role": "user", "content": q}])
    print(r.content)
    print(
        f"\n[model={r.model} tokens={r.usage.tokens_in}+{r.usage.tokens_out}"
        f" latency={r.latency_ms}ms attempts={r.attempts} finish={r.finish_reason}]"
    )
    if r.reasoning:
        print(f"[reasoning {len(r.reasoning)} chars]")
