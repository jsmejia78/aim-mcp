from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from tavily import TavilyClient
import os
from typing import Any, Dict
from dice_roller import DiceRoller
from stock_info import StockInfo
from pydantic import BaseModel, Field

load_dotenv()

mcp = FastMCP("mcp-server")
client = TavilyClient(os.getenv("TAVILY_API_KEY"))

@mcp.tool()
def web_search(query: str) -> str:
    """Search the web for information about the given query"""
    search_results = client.get_search_context(query=query)
    return search_results

@mcp.tool()
def roll_dice(notation: str, num_rolls: int = 1) -> str:
    """Roll the dice with the given notation"""
    roller = DiceRoller(notation, num_rolls)
    return str(roller)

@mcp.tool()
def stock_info(ticker: str) -> Dict[str, Any]:
    """
    Get consolidated stock information about a stock TICKER
    """
    return StockInfo(ticker).get_info()

if __name__ == "__main__":
    mcp.run(transport="stdio")