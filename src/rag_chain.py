# src/rag_chain.py
# ─────────────────────────────────────────────────────────────────────────────
# Assembles the full RAG pipeline using LangChain LCEL.
# Pipeline: Query → Retriever → Prompt → LLM → Answer
# ─────────────────────────────────────────────────────────────────────────────

from langchain_ollama import OllamaLLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from src.config import LLM_MODEL, LLM_TEMPERATURE, LLM_BASE_URL, TOP_K_RESULTS
from src.prompt import BANK_EXEC_PROMPT, FALLBACK_PROMPT
from src.retriever import load_retriever


def format_docs(docs: list) -> str:
    """
    Format retrieved documents into a readable context string.
    Includes source filename and category as a header for each excerpt.
    """
    if not docs:
        return "No relevant past conversations found."

    formatted = []
    for i, doc in enumerate(docs):
        src  = doc.metadata.get("source", f"doc_{i+1}")
        cat  = doc.metadata.get("CATEGORY", "General")
        prof = doc.metadata.get("CUSTOMER_PROFILE", "N/A")
        res  = doc.metadata.get("RESOLUTION", "N/A")

        header = (
            f"[Transcript {i+1}: {src} | "
            f"Category: {cat} | "
            f"Profile: {prof} | "
            f"Resolution: {res}]"
        )
        formatted.append(f"{header}\n{doc.page_content.strip()}")

    return "\n\n" + ("\n\n" + "─" * 60 + "\n\n").join(formatted)


def get_source_list(docs: list) -> list[str]:
    """Return list of source filenames from retrieved docs."""
    return [doc.metadata.get("source", "unknown") for doc in docs]


def build_rag_chain():
    """
    Build and return the full RAG chain.
    Returns: (chain, retriever) tuple
    """
    retriever = load_retriever()
    llm       = OllamaLLM(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        base_url=LLM_BASE_URL
    )

    # ── LCEL RAG Chain ──────────────────────────────────────────────────────────
    rag_chain = (
        {
            "context":  retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | BANK_EXEC_PROMPT
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


def run_query(query: str, verbose: bool = True) -> dict:
    """
    Execute a query through the RAG pipeline.
    Returns dict with answer, sources, and retrieved docs.
    """
    rag_chain, retriever = build_rag_chain()

    # Get retrieved docs separately for source display
    retrieved_docs = retriever.invoke(query)
    sources        = get_source_list(retrieved_docs)

    if verbose:
        print(f"\n📂 Retrieved {len(retrieved_docs)} relevant transcripts: {sources}\n")

    # Run the full RAG chain
    answer = rag_chain.invoke(query)

    return {
        "query":    query,
        "answer":   answer,
        "sources":  sources,
        "docs":     retrieved_docs
    }
