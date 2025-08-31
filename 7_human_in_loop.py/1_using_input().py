from typing import TypedDict,Annotated
from langgraph.graph import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph,END
from dotenv import load_dotenv

load_dotenv()
class AgentState(TypedDict):
    messages:Annotated[list,add_messages]

llm=ChatGroq(model="llama-3.1-8b-instant",temperature=0)

GENERATE_POST="generate_post"
GET_REVIEW_DECISION="get_review_decision"
POST="post"
COLLECT_FEEDBACK="collect_feedback"

def generate_post(state:AgentState):
    return{
        "messages":[llm.invoke(state["messages"])]
    }

def get_review_decision(state:AgentState):
    post_content=state["messages"][-1].content
    print("/n current linkedin post:/n")
    print(post_content)
    print("/n")

    decision=input("Post to linkedin? (Yes/No): ")

    if decision.lower()=="yes":
        return POST
    else:
        return COLLECT_FEEDBACK
    
def post(state:AgentState):
    final_post=state["messages"][-1].content
    print("/n Final Linkedin post: /n")
    print(final_post)
    print("/n Post has been approved and is now live on the linkedin!")

def collect_feedback(state:AgentState):
    feedback=input("how can i improve this")
    return({
        "messages":[HumanMessage(content=feedback)]
    })

graph=StateGraph(AgentState)
graph.add_node(GENERATE_POST,generate_post)
graph.add_node(POST,post)
graph.add_node(GET_REVIEW_DECISION,get_review_decision)
graph.add_node(COLLECT_FEEDBACK,collect_feedback)
graph.set_entry_point(GENERATE_POST)
graph.add_conditional_edges(GENERATE_POST,get_review_decision)
graph.add_edge(POST,END)
graph.add_edge(COLLECT_FEEDBACK,GENERATE_POST)
app=graph.compile()


response=app.invoke({
    "messages":[HumanMessage(content="Write me a linkedin post on the agent taking over content creation")]
})

print(response)



