from openai import AsyncOpenAI

from .config import Settings


class ChatModel:
    def __init__(self, settings: Settings):
        self.client = AsyncOpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=60,
            max_retries=1,
        )
        self.model = settings.model

    async def complete(self, messages: list, tools: list) -> dict:
        # DeepSeek 默认启用思考模式。当前循环只回传标准消息字段，工具调用使用非思考模式。
        options = {}
        if self.client.base_url.host == "api.deepseek.com":
            options["extra_body"] = {"thinking": {"type": "disabled"}}
        response = await self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, **options
        )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError("模型响应被截断")
        msg = choice.message
        result = {"role": "assistant", "content": msg.content or msg.refusal}
        if msg.tool_calls:
            result["tool_calls"] = [
                call.model_dump(exclude_none=True) for call in msg.tool_calls
            ]
        return result
