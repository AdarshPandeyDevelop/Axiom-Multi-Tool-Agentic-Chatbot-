# #Current backend code

from __future__ import annotations

import os
import sqlite3
import tempfile
from typing import Annotated, Any, Dict, Optional, TypedDict

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import requests

load_dotenv()

# --------------------
# 1. LLM + embeddings
# --------------------

llm = ChatGroq(model="llama-3.3-70b-versatile")
# llm = ChatGroq(model="llama-3.1-8b-instant")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------
# 2. PDF retriever store (per thread)
# --------------------
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )

        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


# --------------------
# 3. Tools
# --------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform basic arithmetic. operation must be one of: add, sub, mul, div.
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price for a ticker symbol like AAPL or TSLA.
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    )
    try:
        r = requests.get(url, timeout=10)
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def make_rag_tool(thread_id: str):
    @tool
    def rag_tool(query: str) -> dict:
        """
        Search the uploaded PDF document for information relevant to the query.
        Use this when the user asks about the document or uploaded PDF.
        """
        retriever = _get_retriever(thread_id)
        if retriever is None:
            return {
                "error": "No document indexed for this chat. Please upload a PDF first.",
                "query": query,
            }

        result = retriever.invoke(query)
        context = [doc.page_content for doc in result]
        metadata = [doc.metadata for doc in result]

        return {
            "query": query,
            "context": context,
            "metadata": metadata,
            "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
        }

    return rag_tool


_STATIC_TOOLS = [search_tool, get_stock_price, calculator]


# --------------------
# 4. State
# --------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# --------------------
# 5. Nodes
# --------------------
def chat_node(state: ChatState, config=None):
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    rag_tool_instance = make_rag_tool(thread_id or "")
    all_tools = _STATIC_TOOLS + [rag_tool_instance]
    llm_with_tools = llm.bind_tools(all_tools)

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant with access to tools:\n"
            "- rag_tool: search the uploaded PDF document\n"
            "- web_search / DuckDuckGo: search the internet\n"
            "- get_stock_price: get stock prices by ticker symbol\n"
            "- calculator: do arithmetic\n\n"
            "Use tools when needed. Be concise and helpful."
        )
    )

    messages = [system_message] + state["messages"]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


# --------------------
# 6. Checkpointer
# --------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)

# ── NEW: create chat_titles table alongside LangGraph's own tables ──
conn.execute("""
    CREATE TABLE IF NOT EXISTS chat_titles (
        thread_id TEXT PRIMARY KEY,
        title     TEXT NOT NULL
    )
""")
conn.commit()

checkpointer = SqliteSaver(conn=conn)


def delete_thread(thread_id: str):
    """
    Permanently delete a conversation thread:
    - removes its title from chat_titles
    - removes all LangGraph checkpoints / writes for that thread
    - clears any in-memory PDF retriever
    """
    tid = str(thread_id)

    # 1. Remove title
    conn.execute("DELETE FROM chat_titles WHERE thread_id = ?", (tid,))

    # 2. Remove LangGraph checkpoint data
    for table in ("checkpoints", "checkpoint_writes", "checkpoint_blobs"):
        try:
            conn.execute(
                f"DELETE FROM {table} WHERE thread_id = ?", (tid,)
            )
        except sqlite3.OperationalError:
            pass  # table may not exist in older LangGraph versions

    conn.commit()

    # 3. Clear in-memory retriever + metadata
    _THREAD_RETRIEVERS.pop(tid, None)
    _THREAD_METADATA.pop(tid, None)
# --------------------
# 7. Graph
# --------------------


def _build_graph():
    class DynamicToolNode:
        def __init__(self, static_tools):
            self.static_tools = static_tools

        def __call__(self, state: ChatState, config=None):
            thread_id = ""
            if config and isinstance(config, dict):
                thread_id = config.get("configurable", {}).get("thread_id", "")
            rag = make_rag_tool(thread_id)
            node = ToolNode(self.static_tools + [rag])
            return node.invoke(state, config)

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", DynamicToolNode(_STATIC_TOOLS))

    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    return graph.compile(checkpointer=checkpointer)


chatbot = _build_graph()


# --------------------
# 8. Thread helpers
# --------------------
def retrieve_all_threads():
    all_threads = set()
    try:
        for checkpoint in checkpointer.list(None):
            all_threads.add(checkpoint.config["configurable"]["thread_id"])
    except Exception:
        pass
    return list(all_threads)


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})


# --------------------
# 9. Title helpers (NEW)
# --------------------
def save_title(thread_id: str, title: str):
    """Persist a human-readable title for thread_id. No-op if already set."""
    conn.execute(
        "INSERT OR IGNORE INTO chat_titles (thread_id, title) VALUES (?, ?)",
        (str(thread_id), title),
    )
    conn.commit()


def get_title(thread_id: str) -> str:
    """Return stored title for thread_id, or 'New Chat' if absent."""
    cursor = conn.execute(
        "SELECT title FROM chat_titles WHERE thread_id = ?",
        (str(thread_id),),
    )
    row = cursor.fetchone()
    return row[0] if row else "New Chat"


def retrieve_all_titles() -> dict:
    """Return {thread_id: title} for every stored conversation."""
    cursor = conn.execute("SELECT thread_id, title FROM chat_titles")
    return {row[0]: row[1] for row in cursor.fetchall()}
