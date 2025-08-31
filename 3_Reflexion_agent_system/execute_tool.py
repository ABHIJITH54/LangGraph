
import json
from typing import List
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_tavily import TavilySearch

tavily_tools = TavilySearch(max_results=5)

def execute_tools(state: List[BaseMessage]) -> List[BaseMessage]:
    """Execute search queries suggested by the AI"""
    if not state or not isinstance(state[-1], AIMessage):
        return []

    last_ai_message: AIMessage = state[-1]

    # Try to parse JSON content from AIMessage
    try:
        content_dict = json.loads(last_ai_message.content)
    except Exception:
        return []  # if content not valid JSON, skip

    # search_queries come from AnswerQuestion / ReviseAnswer schema
    search_queries = content_dict.get("search_queries", [])

    if not search_queries:
        return []

    query_results = {}
    for query in search_queries:
        try:
            result = tavily_tools.invoke(query)
            query_results[query] = result
        except Exception as e:
            query_results[query] = {"error": str(e)}

    # Return ToolMessage with all search results
    return [
        ToolMessage(
            content=json.dumps(query_results, indent=2),
            tool_call_id="tavily_search"
        )
    ]
