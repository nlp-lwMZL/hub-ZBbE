from mcp.server.fastmcp import FastMCP

# 通过标准输入输出提供示例工具的 MCP 服务实例。
server = FastMCP("demo")


@server.tool()
def greet(name: str) -> str:
    """为指定名字生成问候语。"""
    return f"你好，{name}！"


if __name__ == "__main__":
    server.run(transport="stdio")
