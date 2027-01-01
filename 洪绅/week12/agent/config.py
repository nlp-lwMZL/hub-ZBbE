import os
from dataclasses import dataclass, field

from dotenv import dotenv_values


@dataclass(frozen=True)
class Settings:
    """一次启动使用的只读配置，打印配置时隐藏模型和搜索密钥。"""

    api_key: str = field(repr=False)
    base_url: str
    model: str
    max_rounds: int
    enable_bash: bool
    deepseek_api_key: str = field(default="", repr=False)

    @classmethod
    def load(cls):
        # 每次连接重新读取本地文件，系统环境变量优先。
        """优先使用环境变量，并校验模型配置和调用轮数。配置缺失或无效时抛出 ValueError。"""
        env = {
            **{k: v for k, v in dotenv_values(".env").items() if v is not None},
            **os.environ,
        }
        # 按组选择配置，避免把旧服务的密钥发给新地址，或反过来。
        if any(name in env for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")):
            key = env.get("LLM_API_KEY", "").strip()
            url = env.get("LLM_BASE_URL", "").strip()
            model = env.get("LLM_MODEL", "").strip()
        else:
            key = env.get("OPENAI_API_KEY", "").strip()
            url = env.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
            model = env.get("AGENT_MODEL", "gpt-4o-mini").strip()
        if not key:
            raise ValueError("请在 .env 中填写 LLM_API_KEY")
        if not url or not model:
            raise ValueError("请同时配置 LLM_BASE_URL 和 LLM_MODEL")
        rounds = int(env.get("MAX_ROUNDS", "8"))
        if not 1 <= rounds <= 50:
            raise ValueError("MAX_ROUNDS 必须在 1 到 50 之间")
        search_key = env.get("DEEPSEEK_API_KEY", "").strip()
        # 只有官方地址才允许复用模型密钥，避免把其他供应商的凭据传给搜索服务。
        if not search_key and url.rstrip("/") in {
            "https://api.deepseek.com",
            "https://api.deepseek.com/v1",
        }:
            search_key = key
        return cls(
            key,
            url,
            model,
            rounds,
            env.get("ENABLE_BASH", "").lower() == "true",
            search_key,
        )
