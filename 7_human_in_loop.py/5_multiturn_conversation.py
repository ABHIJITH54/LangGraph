from typing import TypedDict, Annotated, List
from langgraph.graph import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END, START
from dotenv import load_dotenv
import uuid
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

class State(TypedDict):
    linkedin_topic: str
    generated_post: Annotated[List[str], add_messages]
    human_feedback: Annotated[List[str], add_messages]


def model(state: State):
    """LLM generates a LinkedIn post with human feedback incorporated"""
    print("[model] Generating Content")
    linkedin_topic = state["linkedin_topic"]
    feedback = state["human_feedback"] if "human_feedback" in state else ["No Feedback yet"]

    prompt = f"""
    Linkedin topic: {linkedin_topic}
    Human Feedback: {feedback[-1] if feedback else "No feedback yet"}
    Generate a structured and well-written Linkedin post based on the given topic.
    
    Consider previous human feedback to refine the response.
    """
    response = llm.invoke([
        SystemMessage(content="You are an expert Linkedin content writer"),
        HumanMessage(content=prompt)
    ])

    generated_linkedin_post = response.content
    print(f"[model_node] Generated post:\n{generated_linkedin_post}\n")

    return {
        "generated_post": [AIMessage(content=generated_linkedin_post)],
        "human_feedback": feedback
    }


def human_node(state: State):
    """Human Intervention node - loops back to model unless input is 'done'"""
    print("\n[human_node] awaiting human feedback.....")
    generated_post = state["generated_post"]

    user_feedback = interrupt({
        "generated_post": generated_post,
        "message": "Provide feedback or type 'done' to finish"
    })
    print(f"[human_node] Received human feedback: {user_feedback}")

    if user_feedback.lower() == "done":
        return Command(
            update={"human_feedback": state["human_feedback"] + ["Finalised"]},
            goto="end_node"
        )
    return Command(
        update={"human_feedback": state["human_feedback"] + [user_feedback]},
        goto="model"
    )


def end_node(state: State):
    """Final node"""
    print("\n[end_node] Process Finished")
    if state["generated_post"]:
        print("Final Generated Post :", state["generated_post"][-1])
    else:
        print("No post generated.")
    print("Final Human Feedback :", state["human_feedback"])
    return {
        "generated_post": state["generated_post"],
        "human_feedback": state["human_feedback"]
    }


graph = StateGraph(State)
graph.add_node("model", model)
graph.add_node("human_node", human_node)
graph.add_node("end_node", end_node)

graph.add_edge(START, "model")
graph.add_edge("model", "human_node")


graph.set_entry_point("model")

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

thread_config = {"configurable": {"thread_id": uuid.uuid4()}}

linkedin_topic = input("Enter your LinkedIn topic: ")
initial_state = {
    "linkedin_topic": linkedin_topic,
    "generated_post": [],
    "human_feedback": []
}

for chunk in app.stream(initial_state, config=thread_config):
    for node_id, value in chunk.items():
        if node_id == "__interrupt__":
            while True:
                user_feedback = input("Provide feedback (or type 'done' when finished): ")
                app.invoke(Command(resume=user_feedback), config=thread_config)

                if user_feedback.lower() == "done":
                    break
