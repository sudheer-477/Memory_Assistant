#  Memory Assistant

A personal AI assistant that remembers conversations across sessions.
Ask questions, do calculations, check weather — it remembers everything.

## Features
-  Multi-turn conversation with memory
-  Web search (DuckDuckGo)
-  Calculator
-  Weather (wttr.in)
-  Wikipedia search
-  Persistent memory across sessions
-  Clear memory command

## Tech Stack
- LangGraph — agent orchestration
- Groq (Llama 3.3 70B) — free LLM
- DuckDuckGo — free web search
- Streamlit — chat UI
- JSON — persistent memory storage

## How Memory Works
Session 1 → chat → memory saved to memory.json
Session 2 → loads memory.json → remembers everything
##  Live Demo
https://memoryassistant.streamlit.app/