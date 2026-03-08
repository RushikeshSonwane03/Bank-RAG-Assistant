# src/ingest.py
# ─────────────────────────────────────────────────────────────────────────────
# Loads all transcripts from DATA_DIR, splits, embeds, and saves FAISS index.
# Run once: python -m src.ingest
# ─────────────────────────────────────────────────────────────────────────────

import os
from pathlib import Path
from tqdm import tqdm

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

from src.config import (
    DATA_DIR, FAISS_INDEX_PATH, VECTORSTORE_DIR,
    EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
    TRANSCRIPT_METADATA_FIELDS
)


def parse_metadata(text: str, filename: str) -> dict:
    """Extract structured metadata from the transcript header block."""
    meta = {"source": filename}
    for line in text.splitlines():
        for field in TRANSCRIPT_METADATA_FIELDS:
            if line.startswith(field + ":"):
                meta[field] = line.split(":", 1)[1].strip()
    return meta


def load_transcripts() -> list:
    """Load all .txt files from DATA_DIR and attach metadata."""
    all_docs = []
    files = sorted(DATA_DIR.glob("call_*.txt"))

    if not files:
        raise FileNotFoundError(f"No transcript files found in {DATA_DIR}")

    print(f"Loading {len(files)} transcript files...")

    for file_path in tqdm(files):
        raw_text = file_path.read_text(encoding="utf-8")
        metadata = parse_metadata(raw_text, file_path.name)

        # Strip the metadata header — only embed the dialogue content
        if "---" in raw_text:
            parts = raw_text.split("---", 1)
            dialogue_text = parts[1].strip() if len(parts) > 1 else raw_text
        else:
            dialogue_text = raw_text

        # Attach metadata to document
        from langchain_core.documents import Document
        doc = Document(page_content=dialogue_text, metadata=metadata)
        all_docs.append(doc)

    return all_docs


def split_documents(documents: list) -> list:
    """Split documents into chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "Customer:", "Executive:", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks (avg chunk size ~{CHUNK_SIZE} chars)")
    return chunks


def build_vectorstore(chunks: list):
    """Embed chunks and store in FAISS."""
    print(f"Initializing embedding model: {EMBED_MODEL}")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    print("Building FAISS vector store (this may take a few minutes)...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Persist to disk
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(FAISS_INDEX_PATH)
    print(f"✅ FAISS index saved to: {FAISS_INDEX_PATH}")
    return vectorstore


def main():
    print("=" * 60)
    print("  Bank Executive RAG — Knowledge Base Ingestion")
    print("=" * 60)

    docs   = load_transcripts()
    chunks = split_documents(docs)
    build_vectorstore(chunks)

    print("\n✅ Ingestion complete. You can now run app.py")


if __name__ == "__main__":
    main()
