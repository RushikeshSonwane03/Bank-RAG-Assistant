# src/config.py
# ─────────────────────────────────────────────
# Central configuration for the Bank RAG system
# ─────────────────────────────────────────────

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent.parent
DATA_DIR        = BASE_DIR / "data" / "transcripts"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
FAISS_INDEX_PATH = str(VECTORSTORE_DIR / "faiss_index")

# ── Embedding Model ─────────────────────────────────────────────────────────────
EMBED_MODEL     = "nomic-embed-text"   # Pulled via: ollama pull nomic-embed-text

# ── LLM ────────────────────────────────────────────────────────────────────────
LLM_MODEL       = "gpt-oss:20b"             # Pulled via: ollama pull gpt-oss:20b
LLM_TEMPERATURE = 0.2                  # Low temp for factual banking answers
LLM_BASE_URL    = "http://localhost:11434"

# ── Chunking ───────────────────────────────────────────────────────────────────
CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 50

# ── Retrieval ──────────────────────────────────────────────────────────────────
TOP_K_RESULTS   = 5                    # Number of similar docs to retrieve

# ── Metadata ──────────────────────────────────────────────────────────────────
TRANSCRIPT_METADATA_FIELDS = [
    "TRANSCRIPT_ID",
    "DATE",
    "CATEGORY",
    "CUSTOMER_PROFILE",
    "RESOLUTION"
]
