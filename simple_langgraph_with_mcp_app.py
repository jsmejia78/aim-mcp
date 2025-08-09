# react_mcp_stock.py
import os, json, asyncio
from typing import TypedDict, Annotated, List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from fastmcp import Client as MCPClient
from dotenv import load_dotenv

load_dotenv()

# Config:
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MCP_SERVER_CMD = os.getenv("MCP_SERVER_CMD", "server.py")  # your MCP entrypoint in Cursor

# Planning schema:
class StockArgs(BaseModel):
    ticker: str = Field(..., description="Stock ticker, e.g., AAPL, MSFT, GOOGL")

@tool("stock_info", args_schema=StockArgs)
def stock_info(_: StockArgs) -> Dict[str, Any]:
    """Plan to fetch stock info via MCP 'stock_info' tool. Execution happens in call_mcp."""
    return "Planned stock_info fetch."

# Graph state:
class State(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    pending_calls: list  # raw tool_calls from LLM

# util
def to_jsonable(x):
    if hasattr(x, "model_dump"):   # pydantic v2
        return x.model_dump()
    if hasattr(x, "dict"):         # pydantic v1
        return x.dict()
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return x  # primitives pass through

# Nodes:
class Reason:
    def __init__(self, model: ChatOpenAI):
        # Bind just one planning tool; the LLM decides whether to call it
        self.model = model.bind_tools([stock_info])

    async def __call__(self, state: State) -> State:
        sys = SystemMessage(content=(
            "You follow a simple ReAct loop.\n"
            "- If the user asks about a stock price/financial info, call the tool 'stock_info' with a 'ticker'.\n"
            "- Otherwise, answer directly.\n"
            "Be concise. Only call the tool if it's necessary."
        ))

        reply: AIMessage = await asyncio.to_thread(self.model.invoke, [sys] + state["messages"])

        return {"messages": [reply], "pending_calls": reply.tool_calls or []}

# Call MCP node
class CallMCP:
    def __init__(self, server_cmd: str):
        self.server_cmd = server_cmd

    async def __call__(self, s: State) -> State:

        out_msgs: List[ToolMessage] = []

        async with MCPClient(self.server_cmd) as client:
            try:
                tool_objs = await client.list_tools()
                # fastmcp returns objects; fall back to dict if needed
                tool_names = {
                    getattr(t, "name", (t.get("name") if isinstance(t, dict) else None))
                    for t in tool_objs
                }

            except Exception as e:

                tool_names = set()
                # optional: surface listing failure back to the model
                out_msgs.append(ToolMessage(content=json.dumps({"error": f"list_tools failed: {e}"}),
                                            tool_call_id="t-list"))

            for tc in s.get("pending_calls") or []:
                if tc.get("name") != "stock_info":
                    continue

                args = tc.get("args") or {}
                ticker = (args.get("ticker") or "").strip().upper()

                if "stock_info" not in tool_names:
                    payload = {
                        "error": "MCP tool 'stock_info' not found",
                        "available_tools": sorted(tool_names),
                    }
                elif not ticker:
                    payload = {"error": "Missing 'ticker' for stock_info"}
                else:
                    try:
                        payload = await client.call_tool("stock_info", {"ticker": ticker})
                    except Exception as e:
                        payload = {"error": str(e)}

                out_msgs.append(
                    ToolMessage(
                        content=payload,
                        tool_call_id=tc["id"],         # ← exact id from the assistant tool call
                        name="stock_info",        # ← tool name the assistant called
                    )
                )

        return {"messages": out_msgs, "pending_calls": []}

# Build ReAct graph
llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
reason = Reason(llm)
call_mcp = CallMCP(MCP_SERVER_CMD)

graph = StateGraph(State)
graph.add_node("reason", reason)
graph.add_node("call_mcp", call_mcp)
graph.set_entry_point("reason")

def route(state: State) -> str:
    last = state["messages"][-1] if state["messages"] else None
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "call_mcp"
    return END

graph.add_conditional_edges("reason", route, {"call_mcp": "call_mcp", END: END})
graph.add_edge("call_mcp", "reason")
agent = graph.compile()

# Simple CLI:
async def main():
    import sys
    # Get the user input from the command line
    user = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else \
        "What's the current outlook for AAPL? If needed, fetch stock info."
    
    # Initialize the state
    init: State = {"messages": [HumanMessage(content=user)], "pending_calls": []}

    # Invoke the agent
    final = await agent.ainvoke(init)

    # Get the last AI response
    # Print the last AI response
    answer = next((m.content for m in reversed(final["messages"]) if isinstance(m, AIMessage)), "")
    print("\n=== Assistant ===")
    print(answer or "(no text reply)")

if __name__ == "__main__":
    # run: python simple_langgraph_with_mcp_app.py "Check MSFT price and tell me if it's up in last trading session"
    asyncio.run(main())
