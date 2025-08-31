

# reflexion_graph.py

from typing import List
from langchain_core.messages import BaseMessage, ToolMessage, HumanMessage, AIMessage
from langgraph.graph import END, MessageGraph
from chains import revisor_chain, first_responder_chain
from execute_tool import execute_tools
import json

MAX_ITERATIONS = 2

graph = MessageGraph()

# --- Custom node wrappers ---

def draft_node(state: List[BaseMessage]) -> List[BaseMessage]:
    """Initial draft answer"""
    result = first_responder_chain.invoke({"messages": state})
    # Convert Pydantic model → dict → JSON string
    content_json = json.dumps(result.model_dump(), indent=2)
    return [AIMessage(content=content_json)]

def revisor_node(state: List[BaseMessage]) -> List[BaseMessage]:
    """Revised answer after critique + search"""
    result = revisor_chain.invoke({"messages": state})
    content_json = json.dumps(result.model_dump(), indent=2)
    return [AIMessage(content=content_json)]

# --- Graph construction ---
graph.add_node("draft", draft_node)
graph.add_node("execute_tools", execute_tools)
graph.add_node("revisor", revisor_node)
graph.add_edge("draft", "execute_tools")
graph.add_edge("execute_tools", "revisor")

def event_loop(state: List[BaseMessage]) -> str:
    """Control loop for iteration"""
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state)
    num_iterations = count_tool_visits
    if num_iterations > MAX_ITERATIONS:
        return END
    return "execute_tools"

graph.add_conditional_edges("revisor", event_loop)
graph.set_entry_point("draft")

# Compile app
app = graph.compile()

# Draw the graph
print(app.get_graph().draw_mermaid())

# --- Run once for test ---
initial_question = "How can small businesses leverage AI to grow?"
response = app.invoke([HumanMessage(content=initial_question)])

# Print the full JSON content from the last AIMessage
if isinstance(response, list):
    for msg in response:
        if isinstance(msg, AIMessage):
            try:
                parsed = json.loads(msg.content)
                print(json.dumps(parsed, indent=2))
            except:
                print(msg.content)
else:
    print(response)
