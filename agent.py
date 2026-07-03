from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from typing import TypedDict, Annotated
from duckduckgo_search import DDGS
import wikipedia
import requests
import operator
import json
import os
from dotenv import load_dotenv

load_dotenv()

MEMORY_FILE = "memory.json"

# ============================================
# MEMORY — load and save to JSON
# ============================================
def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return {"summary": "", "history": []}

def save_memory(summary: str, history: list):
    with open(MEMORY_FILE, "w") as f:
        json.dump({"summary": summary, "history": history}, f, indent=2)

def clear_memory():
    if os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)
    return "Memory cleared!"

# ============================================
# TOOLS
# ============================================
@tool
def web_search(query: str) -> str:
    """Search the web for current information and news."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
            return "\n".join([r['body'] for r in results])
    except Exception as e:
        return f"Search failed: {e}"

@tool
def math_calculator(expression: str) -> str:
    """Calculate any math expression like 2+2 or 100*50."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

@tool
def get_weather(city: str) -> str:
    """Get current weather for any city."""
    try:
        return requests.get(
            f"https://wttr.in/{city}?format=3",
            timeout=5
        ).text.strip()
    except Exception as e:
        return f"Error: {e}"

@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for any topic or person."""
    try:
        return wikipedia.summary(query, sentences=3)
    except wikipedia.DisambiguationError as e:
        return wikipedia.summary(e.options[0], sentences=3)
    except Exception as e:
        return f"Error: {e}"

tools = [web_search, math_calculator, get_weather, wikipedia_search]

# ============================================
# AGENT SETUP
# ============================================
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)
llm_with_tools = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]

SYSTEM = SystemMessage(content="""You are a helpful personal assistant.
You have these tools:
- search: web search
- calculator: math calculations
- weather: weather information
- wikipedia_search: general knowledge

Use the correct tool when needed.""")

def llm_node(state):
    messages = [SYSTEM] + state["messages"]
    return {"messages": [llm_with_tools.invoke(messages)]}

def should_continue(state):
    last = state["messages"][-1]
    return "tool" if getattr(last, "tool_calls", None) else "end"

graph = StateGraph(AgentState)
graph.add_node("llm", llm_node)
graph.add_node("tool", ToolNode(tools))
graph.set_entry_point("llm")
graph.add_conditional_edges(
    "llm",
    should_continue,
    {"tool": "tool", "end": END}
)
graph.add_edge("tool", "llm")
agent = graph.compile()

# ============================================
# CHAT FUNCTION — with persistent memory
# ============================================
def chat(user_input: str, chat_history: list, memory: dict) -> tuple:
    # Handle clear memory command
    if user_input.lower() in ["clear memory", "forget everything", "/clear"]:
        msg = clear_memory()
        return msg, [], {"summary": "", "history": []}

    # Build messages with memory context
    messages = []
    if memory["summary"]:
        messages.append(HumanMessage(
            content=f"Previous conversation summary: {memory['summary']}"
        ))
        messages.append(AIMessage(content="I remember our previous conversations."))

    # Add recent chat history
    for msg in chat_history[-6:]:
        messages.append(msg)

    messages.append(HumanMessage(content=user_input))

    # Run agent
    result = agent.invoke({"messages": messages})
    response = result["messages"][-1].content

    # Update history
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response))

    # Save memory every 6 messages
    if len(chat_history) >= 6:
        summary_prompt = f"""Summarise this conversation in 3 sentences:
{chr(10).join([f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content}" for m in chat_history])}"""
        summary = llm.invoke([HumanMessage(content=summary_prompt)]).content
        save_memory(summary, [])
        memory["summary"] = summary
        chat_history = []

    return response, chat_history, memory


# ============================================
# TEST IN TERMINAL
# ============================================
if __name__ == "__main__":
    print("Memory Assistant ready! Type 'quit' to exit, '/clear' to clear memory")
    print("=" * 50)

    memory = load_memory()
    chat_history = []

    if memory["summary"]:
        print(f"Previous memory loaded: {memory['summary'][:100]}...")
        print("=" * 50)

    while True:
        user = input("\nYou: ").strip()
        if user.lower() == "quit":
            break
        if not user:
            continue

        response, chat_history, memory = chat(user, chat_history, memory)
        print(f"Assistant: {response}")