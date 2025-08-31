# from langchain_groq import ChatGroq
# from langchain_core.messages import AIMessage,HumanMessage
# from dotenv import load_dotenv
# from langgraph.graph import add_messages,StateGraph,END
# from typing import TypedDict,Annotated
# from langgraph.checkpoint.memory import MemorySaver

# load_dotenv()

# memory=MemorySaver()

# llm=ChatGroq(model="llama-3.1-8b-instant",temperature=0)

# #creating state
# class chatbotagent(TypedDict):
#     messages:Annotated[list,add_messages]

# #
# def chatbot(state:chatbotagent):
#     return{
#         "messages":[llm.invoke(state["messages"])]
#     }

# #workflow

# graph=StateGraph(chatbotagent)
# graph.add_node("chatbot",chatbot)
# graph.set_entry_point("chatbot")
# graph.add_edge("chatbot",END)
# app=graph.compile(checkpointer=memory)

# config={"configurable":{
#     "thread_id":1
# }}
# response1=app.invoke({
#     "messages":HumanMessage(content="Hi,My name is Abhijith M S")
# },config=config)
# response2=app.invoke({
#     "messages":HumanMessage(content="what is my name?")
# },config=config)

# print(response1)
# print("/n")
# print(response2)


# # while True:
# #     input_user=input("user :")
# #     if (input_user in ["end"]):
# #         break
# #     else:
# #         result=app.invoke({
# #             "messages": HumanMessage(content=input_user)
# #         })
# #         print(result)





from typing import TypedDict,Annotated
from dotenv import load_dotenv
from langchain_core.messages import AIMessage,HumanMessage
from langgraph.graph import StateGraph,END,START,add_messages
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

memory=MemorySaver()

llm=ChatGroq(model="llama-3.1-8b-instant",temperature=0)
search_tools=TavilySearch(max_results=2)
tools=[search_tools]
llm_with_tools=llm.bind_tools(tools=tools)

tool_node=ToolNode(tools=tools)

class AgentState(TypedDict):
    messages:Annotated[list,add_messages]

def chatbot(state:AgentState):
    return({
        "messages":[llm_with_tools.invoke(state["messages"])]
    })

def router(state:AgentState):
    last_msg=state["messages"][-1]
    if (hasattr(last_msg,"tool_calls") and len(last_msg.tool_calls)>0):
        return "tool_node"
    else:
        return END

graph=StateGraph(AgentState)
graph.add_node("chatbot",chatbot)
graph.add_node("tool_node",tool_node)
graph.set_entry_point("chatbot")
graph.add_conditional_edges("chatbot",tool_node)
graph.add_edge("tool_node","chatbot")
app=graph.compile(memory)

config={"configurable":{
    "thread_id":1
}}


while True:
    input_user=input("user :")
    if (input_user in ["end"]):
        break
    else:
        result=app.invoke({
            "messages":[HumanMessage(content=input_user)]
        },config=config)
        print("Assistant",result["messages"][-1].content)


