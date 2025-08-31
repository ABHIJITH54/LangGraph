
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage,HumanMessage
from dotenv import load_dotenv
from langgraph.graph import add_messages,StateGraph,END
from typing import TypedDict,Annotated

load_dotenv()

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
app=graph.compile()


while True:
    input_user=input("user :")
    if (input_user in ["end"]):
        break
    else:
        result=app.invoke({
            "messages": HumanMessage(content=input_user)
        })
        print(result)





