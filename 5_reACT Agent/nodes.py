
from dotenv import load_dotenv
from langgraph.prebuilt.tool_executor import ToolExecutor
from agent_reason_runnable import react_agent_runnable,tools
from react_state import AgentState


load_dotenv()


def reason_node(state: AgentState):
    agent_outcome = react_agent_runnable.invoke({
        "input": state["input"],
        "intermediate_steps": state["intermediate_steps"]
    })
    return {"agent_outcome": agent_outcome}


tool_executor = ToolExecutor(tools)


def act_node(state: AgentState):
    agent_action = state["agent_outcome"]
    # Use ToolExecutor for cleaner execution
    output = tool_executor.invoke(agent_action)
    return {"intermediate_steps": [(agent_action, str(output))]}
