import http.client
import json
import os
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()


class KieResponsesLLM:
    """
    对接 kie.ai 的 /codex/v1/responses 接口。
    该接口不是 OpenAI 的 chat.completions 格式，而是 "Responses API" 风格：
    请求用 input（每条消息 content 是 [{"type": "input_text"/"input_image", ...}] 列表），
    响应用 output（列表里混着 reasoning / message 等条目，文本在
    output[i].content[].text，且 type == "message" 时的条目里）。
    所以这里不复用 openai 库的 chat.completions.create，而是直接用 http.client 按此协议请求。
    """

    def __init__(
        self,
        model: str = None,
        apiKey: str = None,
        host: str = None,
        path: str = None,
        timeout: int = None,
    ):
        self.model = model or os.getenv("KIE_MODEL_ID", "gpt-5-4")
        self.apiKey = apiKey or os.getenv("KIE_API_KEY")
        self.host = host or os.getenv("KIE_BASE_HOST", "api.kie.ai")
        self.path = path or os.getenv("KIE_RESPONSES_PATH", "/codex/v1/responses")
        self.timeout = timeout or int(os.getenv("KIE_TIMEOUT", 60))

        if not self.apiKey:
            raise ValueError("KIE_API_KEY 必须被提供或在 .env 文件中定义。")

    @staticmethod
    def _buildInput(messages: List[Dict[str, str]], imageUrls: Optional[List[str]] = None) -> List[Dict]:
        """把 {"role", "content"} 形式的消息转成 Responses API 的 input 结构。"""
        inputItems = []
        for i, msg in enumerate(messages):
            parts = [{"type": "input_text", "text": msg["content"]}]
            isLastUserMsg = imageUrls and i == len(messages) - 1 and msg.get("role") == "user"
            if isLastUserMsg:
                for url in imageUrls:
                    parts.append({"type": "input_image", "image_url": url})
            inputItems.append({"role": msg["role"], "content": parts})
        return inputItems

    def think(
        self,
        messages: List[Dict[str, str]],
        stream: bool = True,
        imageUrls: Optional[List[str]] = None,
        tools: Optional[List[Dict]] = None,
        toolChoice: Optional[str] = None,
        reasoningEffort: Optional[str] = None,
    ) -> Optional[str]:
        """调用 kie.ai 模型进行思考，并返回其最终文本响应。"""
        body = {
            "model": self.model,
            "stream": stream,
            "input": self._buildInput(messages, imageUrls),
        }
        if tools:
            body["tools"] = tools
        if toolChoice:
            body["tool_choice"] = toolChoice
        if reasoningEffort:
            body["reasoning"] = {"effort": reasoningEffort}

        headers = {
            "Authorization": f"Bearer {self.apiKey}",
            "Content-Type": "application/json",
        }

        print(f"🧠 正在调用 {self.model} 模型 (kie.ai Responses API)...")
        conn = http.client.HTTPSConnection(self.host, timeout=self.timeout)
        try:
            conn.request("POST", self.path, json.dumps(body), headers)
            res = conn.getresponse()

            if res.status >= 400:
                errBody = res.read().decode("utf-8")
                try:
                    errInfo = json.loads(errBody).get("error", {})
                    print(f"❌ 请求失败 ({res.status}): [{errInfo.get('type')}] {errInfo.get('message')}")
                except json.JSONDecodeError:
                    print(f"❌ 请求失败: {res.status} {res.reason}\n{errBody}")
                return None

            if stream:
                return self._handleStream(res)

            data = json.loads(res.read().decode("utf-8"))
            text = self._extractText(data)
            print("✅ 大语言模型响应成功:")
            print(text)
            return text

        except Exception as e:
            print(f"❌ 调用 kie.ai API 时发生错误: {e}")
            return None
        finally:
            conn.close()

    def _handleStream(self, res: http.client.HTTPResponse) -> Optional[str]:
        """
        解析 SSE 流（字段名已按 kie.ai 官方文档 https://docs.kie.ai/cn/market/chat/gpt-5-4 核实）：
        每条消息形如 `data: {...}`，增量文本事件 type 为 "response.output_text.delta"
        （文本片段在 "delta" 字段），结束事件 "response.completed" 携带完整的响应对象
        （形状与非流式响应一致：{"output": [...], "usage": {...}, "status": ...}），
        流以 `data: [DONE]` 结束。若请求里带了自定义 function 工具，还会有
        "response.function_call_arguments.delta" 事件，这里暂不处理（示例里只用了
        内置的 web_search 工具，不产生该事件）。
        """
        print("✅ 大语言模型响应成功 (流式):")
        collected = []
        finalResponse = None

        for rawLine in res:
            line = rawLine.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            dataStr = line[len("data:"):].strip()
            if dataStr == "[DONE]":
                break
            try:
                event = json.loads(dataStr)
            except json.JSONDecodeError:
                continue

            eventType = event.get("type")
            if eventType == "response.output_text.delta":
                delta = event.get("delta", "")
                print(delta, end="", flush=True)
                collected.append(delta)
            elif eventType == "response.completed":
                finalResponse = event.get("response")
            elif "output" in event and "status" in event:
                # 兼容直接把完整响应对象作为最后一条 data 发送的实现方式
                finalResponse = event

        print()

        if collected:
            return "".join(collected)
        if finalResponse:
            return self._extractText(finalResponse)
        return None

    @staticmethod
    def _extractText(response: Dict) -> Optional[str]:
        """从完整响应对象中提取 assistant 消息的最终文本。"""
        for item in response.get("output", []):
            if item.get("type") == "message":
                for content in item.get("content", []):
                    if content.get("type") == "output_text":
                        return content.get("text")
        return None


# --- 客户端使用示例 ---
if __name__ == "__main__":
    try:
        llmClient = KieResponsesLLM()

        exampleMessages = [
            {"role": "user", "content": "写一个快速排序算法"}
        ]

        print("--- 调用 kie.ai Responses API ---")
        responseText = llmClient.think(exampleMessages, stream=True)
        if responseText:
            print("\n--- 完整模型响应 ---")
            print(responseText)

    except ValueError as e:
        print(e)
