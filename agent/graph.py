from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from typing import TypedDict, Annotated
import operator
from agent.tools import create_folder, move_file

class AgentState(TypedDict):
    # state that gets passed between nodes 
    messages: Annotated[list, operator.add]

# tools
tools_map = {
"create_folder": create_folder,
"move_file": move_file
}

# nodes in the graph
def agent_node(state, llm_with_tools):
    response = llm_with_tools.invoke(state["messages"])
    print(f"\n[FILE_ORGANIZER] tool_calls: {response.tool_calls}")
    print(f"[FILE_ORGANIZER]: {response.content}")
    return {"messages": [response]}

def tools_node(state):
    tool_results = []
    last_message = state["messages"][-1]
    for tool_call in last_message.tool_calls:
        print(f"\n[TOOL] calling {tool_call['name']} with {tool_call['args']}")
        tool = tools_map[tool_call["name"]]
        result = tool.invoke(tool_call["args"])
        print(f"[TOOL] result: {result}")
        tool_results.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
    return {"messages": tool_results}


def should_continue(state):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

def build_graph(llm_with_tools):
    graph = StateGraph(AgentState)
    
    graph.add_node("agent", lambda state: agent_node(state, llm_with_tools))
    graph.add_node("tools", tools_node)
    
    graph.set_entry_point("agent")
    
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("tools", "agent")
    
    return graph.compile()