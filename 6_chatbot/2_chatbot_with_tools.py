from typing import TypedDict,Annotated
from langgraph.graph import add_messages,StateGraph,END
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage,AIMessage
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool


load_dotenv()
class Agentchatbot(TypedDict):
    messages:Annotated[list,add_messages]

#Tavily Search Tool  for searching
search_tool=TavilySearch(max_results=3,
    search_depth="basic")
tools=[search_tool]
llm=ChatGroq(model="llama-3.1-8b-instant",temperature=0)
llm_with_tools=llm.bind_tools(tools=tools)

#chatbot gave the responses
def chatbot(state:Agentchatbot):
    return{
        "messages":[llm_with_tools.invoke(state["messages"])]
    }
#to gave the routing
def tool_router(state:Agentchatbot):
    last_message=state["messages"][-1]
    if(hasattr(last_message,"tool_calls") and len(last_message.tool_calls)>0):  #last_message has attribute tool_calls and the toolcalls has content>0
        return "tool_node"
    else:
        return END
# tool node -A tool that runs the tool that is mentioned in the last ai message
tool_node=ToolNode(tools=tools)

graph=StateGraph(Agentchatbot)
graph.add_node("chatbot",chatbot)
graph.add_node("tool_node",tool_node)
graph.set_entry_point("chatbot")
graph.add_conditional_edges("chatbot",tool_router)
graph.add_edge("tool_node","chatbot")
app=graph.compile()

#for continuosly running the loop
while True:
    input_user=input("user :")
    if (input_user in ["end"]):
        break
    else:
        result=app.invoke({
            "messages":[HumanMessage(content=input_user)]
        })
        # print("Assistant:",result["messages"][-1].content)
        print(result)
    


