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

PLEASE GET THE GROQ API FROM THEIR OFFICIAL WEBSITE AND INCLUDE IT, THANK YOU!

### 4. Run the app

```bash
streamlit run app.py
```

---

## Project Structure

```
axiom-chatbot/
├── Axiom_backend.py           # LangGraph agent, tools, PDF ingestion, DB helpers
├── app.py          # Streamlit UI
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

<img width="1920" height="871" alt="Screenshot 2026-04-28 130009" src="https://github.com/user-attachments/assets/1184ad98-f0e1-415f-99ab-6d8dd7ff1fc3" />

<img width="1920" height="868" alt="Screenshot 2026-04-28 131156" src="https://github.com/user-attachments/assets/666c5d7c-48d5-466d-803f-bc40f13dcea1" />

<img width="1920" height="870" alt="Screenshot 2026-04-28 131224" src="https://github.com/user-attachments/assets/78671270-facf-4011-a933-d7503e090317" />

<img width="1920" height="871" alt="Screenshot 2026-04-28 131242" src="https://github.com/user-attachments/assets/3ac84c00-821b-4168-b030-7470fd7c097b" />

<img width="1920" height="868" alt="Screenshot 2026-04-28 131256" src="https://github.com/user-attachments/assets/81bd13d8-4561-40b9-9426-7b978bc98b17" />

<img width="1902" height="868" alt="Screenshot 2026-04-28 131314" src="https://github.com/user-attachments/assets/d8261861-1267-405b-b085-7e8b1689c6b3" />

<img width="1197" height="450" alt="Screenshot 2026-04-28 133914" src="https://github.com/user-attachments/assets/305169be-cb9c-4eb5-b5ee-122b0921339f" />

<img width="1920" height="857" alt="Screenshot 2026-04-28 133935" src="https://github.com/user-attachments/assets/a39253d3-d577-4310-9762-c6372c402a94" />

<img width="371" height="856" alt="Screenshot 2026-04-28 134002" src="https://github.com/user-attachments/assets/4c716bb6-339c-4998-a9fe-024ed25a21fe" />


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

BY - ADARSH PANDEY
