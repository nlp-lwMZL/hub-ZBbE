"""
HTTP 工具层的公共设施：超时、重试、结果归一化。

为什么要单独一层：
  这一讲的公开接口全是「网页内部接口」，不稳定是常态（限频、路径变、偶发超时）。
  如果每个工具各写一份 requests 调用，失败处理就会各写一遍、各错一遍。
  统一到一处之后，「失败三态」只有一种定义，评测和前端才能稳定识别。
"""

import time
from dataclasses import dataclass

import requests

DEFAULT_TIMEOUT = 5.0
DEFAULT_RETRIES = 2

# 复用连接：这些接口都在固定几个域名上，每次新建 TCP+TLS 会让首次调用慢十倍
# （实测过单次 11.8s vs 复用后 110ms）。课堂上第一次调用就卡十几秒是不能接受的。
_SESSION = requests.Session()
_SESSION.headers.update({"Connection": "keep-alive"})


def _reset_session() -> None:
    """
    丢掉整个连接池并新建一个 Session。

    直接 close() 不够：Session 的适配器会被关闭，但对象还在，
    再拿它发请求行为不确定。重建一个最干净。
    """
    global _SESSION
    try:
        _SESSION.close()
    except Exception:
        pass
    _SESSION = requests.Session()
    _SESSION.headers.update({"Connection": "keep-alive"})
DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


@dataclass
class HttpResult:
    """统一的返回结构。ok=False 时 error_type 必定是三种之一。"""
    ok: bool
    data: object = None
    error_type: str | None = None
    error: str = ""
    latency_ms: int = 0


def request(
    method: str,
    url: str,
    *,
    params: dict | None = None,
    data: dict | None = None,
    headers: dict | None = None,
    encoding: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
) -> HttpResult:
    """
    发一个请求并把各种失败收敛成三种类型。

    - timeout      ：连接/读取超时，或重试耗尽后仍是超时
    - exec_error   ：HTTP 非 2xx、连接被重置、解析前就失败
    - 空结果不在这里判：空内容是否算失败取决于业务（行情空串要判失败，
                      新闻查无结果却算正常），所以留给各工具自己决定。
    """
    merged_headers = {"User-Agent": DEFAULT_UA}
    if headers:
        merged_headers.update(headers)

    last_err = ""
    started = time.perf_counter()

    for attempt in range(retries + 1):
        try:
            resp = _SESSION.request(
                method, url, params=params, data=data,
                headers=merged_headers, timeout=timeout,
            )
            latency = int((time.perf_counter() - started) * 1000)

            if resp.status_code >= 400:
                # 404/429 这类是「接口回了但没给数据」，归执行错误；
                # 不重试：重试也还是同样的结果，白白拖慢课堂演示。
                return HttpResult(
                    ok=False, error_type="exec_error",
                    error=f"HTTP {resp.status_code}", latency_ms=latency,
                )

            if encoding:
                text = resp.content.decode(encoding, errors="replace")
            else:
                text = resp.text
            return HttpResult(ok=True, data=text, latency_ms=latency)

        except requests.Timeout:
            last_err = "timeout"
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
                continue
        except requests.RequestException as e:
            last_err = f"exec_error: {e}"
            # 连接类错误值得重试，但**必须先换掉连接池**再重试：
            # 对方（实测东财）会主动关闭连接、甚至直接断连，而 Session 复用的
            # 正是那条已死的 socket，于是重试拿到同样的 RemoteDisconnected。
            _reset_session()
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
                continue

    latency = int((time.perf_counter() - started) * 1000)
    error_type = "timeout" if last_err == "timeout" else "exec_error"
    return HttpResult(ok=False, error_type=error_type, error=last_err, latency_ms=latency)
