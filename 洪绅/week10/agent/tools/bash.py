import asyncio
import os
import signal


async def execute(command: str) -> str:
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
