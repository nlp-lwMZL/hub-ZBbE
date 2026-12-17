import json
from typing import List, Dict, Any
from openai import OpenAI
import sys
# 填入 eval_langid.py 所在文件夹完整路径
EVAL_FOLDER = r"D:\BaiduNetdiskDownload\PYTHON学习视频\week3-深度学习处理文本\week3-深度学习常用组件\语种识别实战"
if EVAL_FOLDER not in sys.path:
    sys.path.append(EVAL_FOLDER)
# ====================== 配置区（这里手动修改填写）======================
LLM_BASE_URL = "https://api.deepseek.com"  # 大模型兼容openai接口地址
LLM_API_KEY = "***" # 可替换
MAX_STEPS = 5  # 最大循环步数，防止死循环
# 【手动填写你的模型文件路径】
LANG_MODEL_PATH = "D:/BaiduNetdiskDownload/PYTHON学习视频/week3-深度学习处理文本/week3-深度学习常用组件/语种识别实战/langid_12.pt"
# =====================================================================

client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

from eval_langid import init_lang_model, lang_classify_service
# 程序启动执行一次
init_lang_model(LANG_MODEL_PATH)

# -------------------------- 工具1：12语种分类模型 --------------------------
def lang_classify(text: str) -> Dict[str, Any]:
    """
    工具：12语种分类
    :param text: 需要识别语种的输入文本
    :return: ok, error_type, content
    """
    try:
        # ========== 这里接入你的语种模型，LANG_MODEL_PATH为占位路径 ==========
        # model = load_model(LANG_MODEL_PATH)
        # res = model.predict(text)
        lang, conf = lang_classify_service(text)
        content = f"""【语种分类结果】
输入文本：{text}
识别语种编码：{lang}
置信度：{conf:.3f}
模型文件路径：{LANG_MODEL_PATH}
"""
        return {"ok": True, "error_type": None, "content": content}
    except Exception as e:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": f"""【语种分类·调用失败】执行模型推理异常。
异常信息：{str(e)}
下一步：检查模型路径是否正确，确认输入文本不为空，重试一次；仍然失败如实告知用户。
注意：这是调用故障，不要编造语种结果。"""
        }

# -------------------------- 工具2：安全封装eval表达式求值 --------------------------
def safe_eval(expr: str) -> Dict[str, Any]:
    """
    工具：封装eval做简单数学表达式计算，做简单黑名单防护
    :param expr: 数学表达式字符串，例如 "(1+2)*3"
    :return: ok, error_type, content
    """
    # 简单安全过滤，禁止危险关键字
    black_list = ["import", "os", "sys", "globals", "locals", "__", "exec"]
    for kw in black_list:
        if kw in expr:
            return {
                "ok": False,
                "error_type": "exec_error",
                "content": f"""【表达式计算·调用失败】检测到不安全关键字 {kw}，拒绝执行。
下一步：请提供纯数学运算表达式，不允许执行系统代码。不要编造计算结果。"""
            }
    try:
        # 只允许简单数字运算
        result = eval(expr, {"__builtins__": {}}, {})
        content = f"""【表达式计算结果】
表达式：{expr}
计算结果：{result}
"""
        return {"ok": True, "error_type": None, "content": content}
    except SyntaxError as e:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": f"""【表达式计算·参数错误】表达式语法非法。
收到输入：{expr}
错误信息：{str(e)}
正确示例：(1+2)*10、pow(2,8)
下一步：按照数学表达式格式重新调用，不要编造结果。"""
        }
    except Exception as e:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": f"""【表达式计算·调用失败】执行出错。
异常信息：{str(e)}
下一步：检查表达式，重试一次，失败就如实告知用户，禁止编造答案。"""
        }

# 工具注册表：工具名字映射到函数
TOOL_REGISTRY = {
    "lang_classify": lang_classify,
    "safe_eval": safe_eval
}

# 工具schema，给function calling使用
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "lang_classify",
            "description": "对输入文本做12语种识别分类。当需要判断一段文本是什么语言的时候使用本工具。不要用于数学计算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "待识别语种的文本"}
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "safe_eval",
            "description": "执行简单数学表达式计算。遇到数学计算需求调用该工具，不要用于语种识别。只支持数字运算，禁止系统操作代码。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "数学表达式字符串，如'(100+20)*5'"}
                },
                "required": ["expr"]
            }
        }
    }
]



async def run_agent(user_query: str):
    """课程PPT标准最小Agent循环"""
    system_prompt = "你可以调用工具完成用户任务。不知道的信息不要编造，工具查不到如实告诉用户。"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query}
    ]
    step = 0
    while step < MAX_STEPS:
        resp = client.chat.completions.create(
            model="deepseek-flash",
            messages=messages,
            tools=TOOLS_SCHEMA,
            temperature=0.1
        )
        msg = resp.choices[0].message
        # ============ 打印轨迹：模型想要调用什么工具 ============
        print(f"\n--------【Step {step}】--------")
        if msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"🔧 准备调用工具: {tc.function.name}")
                print(f"📥 工具参数: {tc.function.arguments}")
        else:
            print("✅ 模型不再调用工具，直接生成最终回答")
        # ========================================================
        # 没有工具调用，直接返回答案，循环结束
        if not msg.tool_calls:
            return msg.content

        # 把assistant完整消息回填（课程重点：整条回填，不能只拿参数）
        messages.append(msg.model_dump())

        # 遍历所有工具调用，逐个执行，回填tool消息
        for tc in msg.tool_calls:
            func_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                # JSON解析失败，把错误当做exec_error回填
                err_content = """【参数解析错误】模型输出的参数不是合法JSON。
下一步：修正参数格式，重新调用，禁止编造结果。"""
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": err_content
                })
                continue

            # 执行工具
            tool_func = TOOL_REGISTRY.get(func_name)
            if not tool_func:
                ret_content = f"""【工具不存在】工具 {func_name} 未注册。
下一步：选择已有的工具 lang_classify / safe_eval，不要编造工具名称。"""
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": ret_content})
                continue
            tool_ret = tool_func(**args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_ret["content"]
            })
        step += 1

    # ========= 步数耗尽兜底收尾调用（课程PPT强制要求：不再允许调用工具） =========
    closing_msg = messages + [{
        "role": "user",
        "content": f"(系统提示：已经达到最大步数 {MAX_STEPS}。只能基于已经获取到的工具结果回答，禁止调用任何工具，拿不到信息如实说明，严禁编造内容)"
    }]
    final_resp = client.chat.completions.create(
        model="deepseek-flash",  # ✅这里也必须补！
        messages=closing_msg,
        tools=None,
        temperature=0.1)
    return final_resp.choices[0].message.content


# ---------------- 测试入口 ----------------
if __name__ == "__main__":
    import asyncio

    async def test():
        print("===测试1：语种识别===")
        ans1 = await run_agent("帮我识别语言：How are you doing today?")
        print(ans1)

        print("\n===测试2：数学计算===")
        ans2 = await run_agent("计算 (128 + 72) * 5")
        print(ans2)

    asyncio.run(test())
