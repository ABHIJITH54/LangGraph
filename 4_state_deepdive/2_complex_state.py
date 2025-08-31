from typing import List,TypedDict,Annotated
from langgraph.graph import StateGraph,END
import operator

class simplestate(TypedDict):
    count:int
    sum:Annotated[int,operator.add]
    History:Annotated[List[int],operator.concat]

state={
    "count":0,
    "sum":0,
    "History":[]
}

def increment(state:simplestate)->simplestate:
    newcount=state["count"]+1
    return{
        "count":newcount,
        "sum":newcount,
        "History":[newcount]
    }

def should_continue(state):
    if(state["count"]<5):
        return "increment"
    else:
        return END

graph=StateGraph(simplestate)
graph.add_node("increment",increment)
graph.set_entry_point("increment")
graph.add_conditional_edges("increment",should_continue)
app=graph.compile()
result=app.invoke(state)
print(result)

