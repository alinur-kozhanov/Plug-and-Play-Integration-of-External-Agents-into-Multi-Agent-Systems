# Plug-and-Play Integration of External Agents into Multi-Agent Systems

Proof-of-concept code for plugging an external agent into an existing multi-agent system without modifying the host.

The external agent is a [LangGraph](https://www.langchain.com/langgraph) ReAct agent exposed as an [MCP](https://modelcontextprotocol.io) server. A host multi-agent system (for example OpenClaw) calls it as an MCP tool (inbound), and the agent can call back into the host over the host's public HTTP API to discover and invoke the host's agents directly (outbound).

## Components

- `src/server.py` — MCP server (FastMCP, SSE transport) exposing a single `query_langgraph` tool.
- `src/agent.py` — LangGraph ReAct agent. `run(query)` is a stateless one-shot entry point; `chat()` is an interactive multi-turn loop.
- `src/tools.py` — the agent's tools: `get_weather`, `call_main_agent`, `list_openclaw_agents` and `call_openclaw_agent`.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in the values
```

| Variable | Purpose |
|----------|---------|
| `LLM_BASE_URL` | OpenAI-compatible API endpoint |
| `LLM_MODEL` | Model name |
| `LLM_API_KEY` | API key |
| `OPENCLAW_GATEWAY_URL` | Host gateway base URL |
| `OPENCLAW_GATEWAY_TOKEN` | Bearer token for the host gateway |

## Running

| Task | Command |
|------|---------|
| Start the MCP server (SSE on port 8000) | `python src/server.py` |
| Interactive chat | `python src/agent.py` |
| One-shot query | `python src/agent.py "your question here"` |

Run the scripts from the repository root so Python resolves the in-package imports.
