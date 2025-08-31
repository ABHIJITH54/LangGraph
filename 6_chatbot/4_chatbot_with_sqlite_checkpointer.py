from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage,HumanMessage
from dotenv import load_dotenv
from langgraph.graph import add_messages,StateGraph,END
from typing import TypedDict,Annotated
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

sqlite_conn=sqlite3.connect("checkpoint.sqlite",check_same_thread=False)

load_dotenv()

memory=SqliteSaver(sqlite_conn)

llm=ChatGroq(model="llama-3.1-8b-instant",temperature=0)

#creating state
class chatbotagent(TypedDict):
    messages:Annotated[list,add_messages]

#
def chatbot(state:chatbotagent):
    return{
        "messages":[llm.invoke(state["messages"])]
    }

#workflow

graph=StateGraph(chatbotagent)
graph.add_node("chatbot",chatbot)
graph.set_entry_point("chatbot")
graph.add_edge("chatbot",END)
app=graph.compile(checkpointer=memory)

config={"configurable":{
    "thread_id":1
}}



while True:
    input_user=input("user :")
    if (input_user in ["end"]):
        break
    else:
        result=app.invoke({
            "messages": HumanMessage(content=input_user)
        },config=config)
        print("assistant",result["messages"][-1].content)





