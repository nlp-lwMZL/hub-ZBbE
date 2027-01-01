import json

from .loop import run_agent
from .memory import Memory
from .tools.registry import Registry


def display(text: str):
    """输出并立即刷新终端，转义换行和制表符以外的不可打印字符。"""
    # 保留换行和缩进，避免工具输出中的终端控制符清屏或改写日志。
    print(
        "".join(c if c.isprintable() or c in "\n\t" else repr(c)[1:-1] for c in text),
        flush=True,
    )


async def interact(model, registry: Registry, max_rounds: int):
    """逐行处理命令和提问，保留成功轮次，遇到输入结束或退出命令时返回。"""
    memory = Memory()
    history = []
    turn = 1
    display(
        f"模型 {model.model} · /history 查看上下文 · /clear 清空上下文 · /memories 查看长期记忆 · /forget 编号 删除记忆 · /exit 退出"
    )
    while True:
        try:
            question = input("\n你 > ").strip()
        except EOFError:
            return
        if not question:
            continue
        if question in ("/exit", "/quit"):
            return
        if question.startswith("/forget ") or question == "/memories":
            if question.startswith("/forget "):
                memory.forget(question.removeprefix("/forget "))
            display(json.dumps(memory.notes(), ensure_ascii=False))
            continue
        if question == "/clear":
            history.clear()
            turn = 1
            display("已清空本次会话记忆")
            continue
        if question == "/history":
            display(
                json.dumps(history, ensure_ascii=False, indent=2)
                if history
                else "暂无对话记录"
            )
            continue

        display(f"第 {turn} 轮对话 · 带入 {len(history)} 条历史消息")
        try:
            await run_agent(
                question,
                model,
                registry,
                max_rounds,
                history=history,
                memory=memory,
                trace=display,
            )
        except Exception as exc:  # noqa: BLE001 - 单轮失败后允许用户继续提问
            display(f"[本轮失败] {type(exc).__name__} {exc}，本轮未写入记忆")
            continue
        turn += 1
