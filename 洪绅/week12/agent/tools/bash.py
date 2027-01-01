import asyncio
import os
import signal
import sys


async def bash(command: str) -> str:
    """仅在交互终端获得明确确认后执行命令，合并标准输出和错误输出，并限制执行时间和输出量。"""
    if (
        not sys.stdin.isatty()
        or input(f"允许在当前目录执行 {command!r} 吗？输入 yes 确认 > ") != "yes"
    ):
        return "未获用户授权，命令未执行"
    proc = await asyncio.create_subprocess_exec(
        "/bin/bash",
        "--noprofile",
        "--norc",
        "-c",
        command,
        env={"PATH": os.defpath, "LANG": "en_US.UTF-8"},
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    output = bytearray()
    try:
        async with asyncio.timeout(15):
            while chunk := await proc.stdout.read(4096):
                output.extend(chunk)
                if len(output) > 16384:
                    return "命令输出过大，已终止"
            code = await proc.wait()
            return f"退出码 {code}\n{output.decode(errors='replace')}"
    finally:
        # 超时、取消或脚本留下后台子进程时清理该进程组。
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()
