# Axiom — Multi-Tool AI Chatbot

> A LangGraph-powered conversational AI with PDF RAG, live web search, stock price lookup, and arithmetic — all in a clean Streamlit interface with persistent multi-thread memory.

---

## Overview

Axiom is a full-stack AI chatbot built with **LangGraph** for agent orchestration and **Streamlit** for the frontend. It supports multiple independent conversation threads (each with its own memory and document context), PDF ingestion via FAISS-based RAG, live web search via DuckDuckGo, real-time stock price fetching from Alpha Vantage, and a calculator — all routed intelligently by a Llama 3.3 70B model via Groq.

---

## Features

- **Multi-thread conversations** — Each chat is a separate LangGraph thread with its own SQLite-backed memory. Switch between past conversations from the sidebar.
- **PDF RAG** — Upload a PDF per chat. The document is chunked, embedded using `sentence-transformers/all-MiniLM-L6-v2`, stored in a FAISS vector store, and retrieved at query time.
- **Live web search** — DuckDuckGo integration for real-time internet lookups.
- **Stock price tool** — Fetch live stock quotes by ticker symbol (powered by Alpha Vantage API).
- **Calculator** — Arithmetic operations (add, subtract, multiply, divide).
- **Persistent chat history** — Conversations persist across app restarts via SQLite checkpointing (`SqliteSaver`).
- **Auto-titled chats** — First user message auto-generates a conversation title.
- **Delete conversations** — Per-thread delete with confirmation, cleaning up both DB records and in-memory retrievers.
- **LangSmith tracing** — Full observability on every agent run.

---

## Architecture

```
User Input (Streamlit)
        │
        ▼
  chat_node (LLM + bound tools)
        │
        ├── No tool call → return response
        │
        └── Tool call detected
                │
                ▼
          DynamicToolNode
          ├── rag_tool        (FAISS retriever, per-thread)
          ├── search_tool     (DuckDuckGo)
          ├── get_stock_price (Alpha Vantage)
          └── calculator
                │
                ▼
          chat_node (synthesize tool result → final response)
```

State is managed via `ChatState` (TypedDict with `add_messages` reducer). Persistence is handled by `SqliteSaver` from LangGraph.

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Llama 3.3 70B via Groq |
| Agent Framework | LangGraph |
| RAG | LangChain + FAISS + HuggingFace Embeddings |
| PDF Parsing | PyPDFLoader |
| Web Search | DuckDuckGo (langchain-community) |
| Stock Data | Alpha Vantage API |
| Memory / Checkpointing | SQLite via `SqliteSaver` |
| Frontend | Streamlit |
| Observability | LangSmith |

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/your-username/axiom-chatbot.git
cd axiom-chatbot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_api_key
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=axiom-chatbot
```

### 4. Run the app

```bash
streamlit run frontend.py
```

---

## Project Structure

```
axiom-chatbot/
├── backend.py           # LangGraph agent, tools, PDF ingestion, DB helpers
├── frontend.py          # Streamlit UI
├── requirements.txt
├── .env                 # (not committed)
├── .streamlit/
│   └── config.toml      # Theme + upload size config
└── chatbot.db           # Auto-created SQLite DB (not committed)
```

---

## How It Works

### PDF RAG Flow
1. User uploads a PDF via the sidebar.
2. `PyPDFLoader` parses the document; `RecursiveCharacterTextSplitter` chunks it (1000 chars, 200 overlap).
3. Chunks are embedded with `all-MiniLM-L6-v2` and stored in a per-thread FAISS index.
4. When the user asks about the document, `rag_tool` retrieves the top-4 relevant chunks and passes them as context to the LLM.

### Multi-Thread Memory
- Each conversation gets a UUID-based `thread_id`.
- LangGraph's `SqliteSaver` persists the full message history per thread.
- Thread titles are stored in a `chat_titles` table in the same SQLite DB.

---

## Screenshots

> *(Add your own screenshots here)*

---

## Future Improvements

- [ ] CRAG (Corrective RAG) with relevance grading
- [ ] LangGraph multi-agent orchestration
- [ ] MCP server exposure
- [ ] Support for multiple PDFs per thread
- [ ] Dark mode toggle in-app

---

## License

MIT