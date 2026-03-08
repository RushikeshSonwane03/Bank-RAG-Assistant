# src/retriever.py
# ─────────────────────────────────────────────────────────────────────────────
# Loads FAISS index and provides similarity search.
# ─────────────────────────────────────────────────────────────────────────────

from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

from src.config import FAISS_INDEX_PATH, EMBED_MODEL, TOP_K_RESULTS


def load_retriever():
    """Load FAISS index from disk and return a LangChain retriever."""
    index_path = Path(FAISS_INDEX_PATH)

    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at '{FAISS_INDEX_PATH}'.\n"
            "Please run ingestion first:  python -m src.ingest"
        )

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS}
    )
    return retriever


def retrieve(query: str) -> list:
    """Run a similarity search. Returns list of Document objects."""
    retriever = load_retriever()
    docs = retriever.invoke(query)
    return docs


# ── Smoke test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_query = "What questions do new home loan customers commonly ask?"
    print(f"Test query: {test_query}\n")
    results = retrieve(test_query)
    print(f"Retrieved {len(results)} documents:\n")
    for i, doc in enumerate(results):
        src = doc.metadata.get("source", "unknown")
        cat = doc.metadata.get("CATEGORY", "N/A")
        print(f"  [{i+1}] {src} | Category: {cat}")
        print(f"       Preview: {doc.page_content[:120].strip()}...")
        print()
