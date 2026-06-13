from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from agent import run

load_dotenv()

mcp = FastMCP("OpenClaw")


@mcp.tool()
async def query_langgraph(prompt: str) -> str:
    """Send a prompt to the external LangGraph agent and return its response."""
    return await run(prompt)


if __name__ == "__main__":
    mcp.run(transport="sse")
