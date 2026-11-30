# ChatGPT Clone with Conversation Summarization

A conversational assistant that keeps a **rolling summary memory** of earlier turns alongside recent messages, allowing you to inspect the live conversation summary anytime from the sidebar.

## Core Concepts
- **Rolling Summary Memory:** After each exchange, the LLM updates a compact summary of prior turns instead of sending unbounded raw history.
- **Hybrid Context Window:** Combines the running summary (`SystemMessage`) with recent turns (`HumanMessage`/`AIMessage`).

## Run Locally
```bash
ollama pull llama3.2:1b
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
