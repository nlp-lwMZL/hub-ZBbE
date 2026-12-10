# 第 9 周作业 · 大模型调用计算器

参考课件的 Function Calling 模式。模型将自然语言转换为算式，返回带有 `expression` 参数的 `calculate` 调用。Python 在本地执行算式，再把结果连同原调用的 `tool_call_id` 发给模型，由模型生成最终回答。[课件示例](../../courseware/week09/code/modes/function_call/README.md) · [DeepSeek 工具调用文档](https://api-docs.deepseek.com/guides/tool_calls/)

## 运行

在本目录使用 Python 3.10 或更新版本。默认连接 DeepSeek 的 `deepseek-flash` 模型。可复用已配置的 `LLM_API_KEY` 或 `DEEPSEEK_API_KEY`。若使用其他兼容 Chat Completions 且支持工具调用的服务，同时设置 `LLM_BASE_URL`、`LLM_MODEL` 和对应的 `LLM_API_KEY`。[DeepSeek API 文档](https://api-docs.deepseek.com/api/create-chat-completion/)

```bash
python3 -m pip install -r requirements.txt
export LLM_API_KEY='替换为你的 API 密钥'
python3 main.py '买 3 件每件 220 元的商品，打 8.5 折后再加 12 元运费，一共多少钱？'
```

调用轨迹会显示在标准错误，最终回答会显示在标准输出。上例的预期轨迹中，工具算式等价于 `220 * 3 * 0.85 + 12`，最后得到 **573 元**。模型也可以在一轮返回多个调用，程序会逐一执行和回填。

## 计算规则

`calculator.py` 定义工具的 JSON Schema，并用 Python AST 解析十进制数字、正负号、括号和 `+ - * /`。四则运算使用 28 位有效数字的十进制精度。除零、语法错误或参数类型错误会作为结构化错误返回给模型。Python 本地计算可独立验证，无需 API 密钥。

```bash
python3 -c 'from calculator import calculate; print(calculate("220 * 3 * 0.85 + 12"))'
```
