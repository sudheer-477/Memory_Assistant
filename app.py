import streamlit as st
from agent import chat, load_memory, clear_memory
from langchain_core.messages import HumanMessage, AIMessage

# Page config
st.set_page_config(
    page_title="Memory Assistant",
    layout="centered"
)

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "memory" not in st.session_state:
    st.session_state.memory = load_memory()
if "display_history" not in st.session_state:
    st.session_state.display_history = []

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:
    st.title(" Memory")

    # Show current memory
    if st.session_state.memory["summary"]:
        st.success("Memory loaded from previous session")
        st.caption(" What I remember:")
        st.info(st.session_state.memory["summary"])
    else:
        st.warning("No previous memory found")

    st.divider()

    # Clear memory button
    if st.button(" Clear Memory", use_container_width=True):
        clear_memory()
        st.session_state.memory = {"summary": "", "history": []}
        st.session_state.chat_history = []
        st.session_state.display_history = []
        st.success("Memory cleared!")
        st.rerun()

    st.divider()

    # Tools available
    st.caption("🛠️ Available Tools")
    st.markdown("""
    -  Web Search
    -  Calculator
    -  Weather
    -  Wikipedia
    """)

    st.divider()
    st.caption("Commands")
    st.markdown("""
    - `/clear` — clear memory
    - `quit` — exit
    """)

# ============================================
# MAIN CHAT UI
# ============================================
st.title(" Memory Assistant")
st.caption("I remember our conversations across sessions")

# Display chat history
for msg in st.session_state.display_history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "tool" in msg:
            st.caption(f" Used: {msg['tool']}")

# Chat input
if question := st.chat_input("Ask me anything..."):

    # Show user message
    st.session_state.display_history.append({
        "role": "user",
        "content": question
    })
    with st.chat_message("user"):
        st.write(question)

    # Get response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response, st.session_state.chat_history, st.session_state.memory = chat(
                question,
                st.session_state.chat_history,
                st.session_state.memory
            )
        st.write(response)

    # Save to display history
    st.session_state.display_history.append({
        "role": "assistant",
        "content": response
    })

    # Update memory in sidebar
    if st.session_state.memory["summary"]:
        st.rerun()