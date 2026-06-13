import asyncio
import os
import sys
import uuid
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent, ToolNode

from tools import call_main_agent, call_openclaw_agent, get_weather, list_openclaw_agents

load_dotenv()

LLM_BASE_URL = os.environ["LLM_BASE_URL"]
LLM_MODEL = os.environ["LLM_MODEL"]
LLM_API_KEY = os.environ["LLM_API_KEY"]


def make_llm() -> ChatOpenAI:
    return ChatOpenAI(base_url=LLM_BASE_URL, model=LLM_MODEL, api_key=LLM_API_KEY)


def make_agent() -> Any:
    return create_react_agent(
        make_llm(),
        ToolNode([call_main_agent, list_openclaw_agents, call_openclaw_agent, get_weather], handle_tool_errors=True),
        checkpointer=MemorySaver(),
    )


def extract_final_answer(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if getattr(msg, "type", None) == "ai" and getattr(msg, "content", None):
            return str(msg.content)
    return "(no response)"


async def run(query: str) -> str:
    """Send one user query to the agent and return the final assistant text."""
    agent = make_agent()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 10}
    response: dict[str, Any] = await agent.ainvoke({"messages": [("user", query)]}, config)
    return extract_final_answer(response.get("messages", []))


async def chat() -> None:
    agent = make_agent()
    thread_id = str(uuid.uuid4())

    print("Interactive chat. Commands: /exit, /reset\n")
    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            return
        if user_text == "/reset":
            thread_id = str(uuid.uuid4())
            print("(history cleared)\n")
            continue

        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 10}
        response: dict[str, Any] = await agent.ainvoke({"messages": [("user", user_text)]}, config)
        print(f"\nAgent> {extract_final_answer(response.get('messages', []))}\n")


async def main() -> None:
    if len(sys.argv) < 2:
        await chat()
        return

    query = sys.argv[1]
    print(f"Query: {query}\n")
    answer = await run(query)
    print(f"Agent: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
