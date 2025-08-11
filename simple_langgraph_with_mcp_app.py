# mcp_react_agent_simple.py
import os
import asyncio
from typing import Dict, Any, List
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages.ai import AIMessage
from pprint import pprint

load_dotenv()

class MCPReActAgent:
    def __init__(
        self,
        servers: Dict[str, Dict[str, Any]],
        openai_model: str = None,
        system_prompt: str = "You are a concise assistant. Use tools when helpful.",
        temperature: float = 0.0,
    ):
        # LLM model
        self.model_name = openai_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.llm = ChatOpenAI(model=self.model_name, temperature=temperature)

        # MCP client
        self.mcp_client = MultiServerMCPClient(servers)

        # Get tools synchronously
        tools = asyncio.run(self.mcp_client.get_tools())

        # Create a ReAct agent using option from prebuilt
        self.agent = create_react_agent(self.llm, tools, prompt=system_prompt)

        self.final_state = None

    def chat(self, message: str) -> str:
        """Blocking call, returns the assistant's final text."""
        self.final_state = asyncio.run(
            self.agent.ainvoke({"messages": [{"role": "user", "content": message}]})
        )

        # Extract messages from the state
        self.msgs: List[Dict[str, Any]] = self.final_state.get("messages", [])

        # Get the final message from the agent
        for msg in reversed(self.msgs):
            if type(msg) == AIMessage:
                content = msg.content
                return str(content)
        return ""
    
    def get_final_state(self) -> Dict[str, Any]:
        return self.final_state
    
    def get_msgs(self) -> List[Dict[str, Any]]:
        return self.msgs

# Example usage
if __name__ == "__main__":

    servers = {
        "mcp-server": {
            "command" : "uv",
            "args" : ["--directory", "C:\\_home\\AIM-13\\AIE7-MCP-Session", "run", "server.py"],
            "transport" : "stdio",
        }
    }

    agent = MCPReActAgent(servers)
    
    print("--------------------------------")
    print("What would you like to do? ... (1) Roll dice, (2) Search the web, (3) Get stock info")
    print("--------------------------------")
    print("Enter your choice: ")
    choice = input()
    if choice == "1":
        print(agent.chat("What would be dice roll of 2d20k1?"))
    elif choice == "2":     
        print(agent.chat("What is the capital of France?"))
    elif choice == "3":
        print(agent.chat("Check MSFT price today and tell me if it went up or down with respect to the last trade day close (not today)"))
    else:
        print("Invalid choice")

    print("--------------------------------")
    # Debugging:
    # pprint(agent.get_msgs())