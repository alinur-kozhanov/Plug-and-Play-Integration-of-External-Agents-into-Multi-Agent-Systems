import os
import re

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

OPENCLAW_GATEWAY_URL = os.environ["OPENCLAW_GATEWAY_URL"]
OPENCLAW_GATEWAY_TOKEN = os.environ["OPENCLAW_GATEWAY_TOKEN"]


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city. Use this for any weather-related questions.
    Returns a one-line summary with temperature and conditions (e.g. 'Munich: 🌦 +12°C').
    Example: get_weather('Munich')"""
    resp = requests.get(f"https://wttr.in/{city}?format=3", timeout=10)
    resp.raise_for_status()
    return resp.text


def _call_agent(agent_id: str, message: str) -> str:
    resp = requests.post(
        f"{OPENCLAW_GATEWAY_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENCLAW_GATEWAY_TOKEN}",
            "Content-Type": "application/json",
            "x-openclaw-agent-id": agent_id,
        },
        json={"model": "openclaw", "messages": [{"role": "user", "content": message}], "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()


@tool
def call_main_agent(message: str) -> str:
    """Send a message to the main OpenClaw agent and return its response.
    Main agent posesses varied tools, like a browser, a cron job, a webhook, etc.
    Use this for general-purpose tasks: web search, looking up addresses or facts,
    answering questions that require up-to-date information, or anything not covered
    by a more specific agent. Do not use this to trigger sub-agents — their output
    will not be returned. For sub-agent tasks, use list_openclaw_agents + call_openclaw_agent instead.
    If the main agent is not able to answer the question, you should use the list_openclaw_agents tool to find the right agent to delegate the task to."""
    return _call_agent("main", message)


@tool
def list_openclaw_agents() -> str:
    """Discover the available OpenClaw agents with their IDs and descriptions.
    Call this first when you need to delegate a task to a specific agent and don't
    know which agent ID to use. Returns a list in the format: ID: <id> — <description>.
    After calling this, use call_openclaw_agent with the appropriate agent ID."""
    return _call_agent(
        "main",
        "List your available subagents. For each one provide: "
        "the agent ID (exactly as configured) and a one-line description of what it does. "
        "Format: ID: <id> — <description>",
    )


@tool
def call_openclaw_agent(agent_id: str, message: str) -> str:
    """Send a message to a specific OpenClaw agent by ID and return its response directly.
    Use this instead of call_main_agent when you need the output of a specific sub-agent.
    Call list_openclaw_agents first if you don't know the agent ID."""
    return _call_agent(agent_id, message)
