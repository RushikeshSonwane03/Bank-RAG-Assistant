# 🏦 Bank Executive RAG Assistant

> **Individual Assignment 1** — Architecting and Deploying LLMs  
> **Job Selected:** Bank Executive ·
> **Task:** Answer customers' account-related questions  
> **Student:** Rushikesh Sonwane

A Retrieval-Augmented Generation (RAG) system that helps junior bank executives answer customer queries by retrieving insights from a curated knowledge base of 50 expert conversation transcripts.

📄 **[Read the Full Assignment Report →](./Assignment_1_Report.md)**

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | `gpt-oss:20b` via Ollama |
| Embeddings | `nomic-embed-text` via Ollama |
| Vector Store | FAISS (CPU) |
| Framework | LangChain (LCEL) |
| Web UI | Streamlit |
| Testing | Pytest |

---

## Project Structure

```
bank-rag-assistant/
├── app.py                  # CLI entry point
├── app_ui.py               # Streamlit web UI
├── generate_kb.py          # KB generator (50 synthetic transcripts)
├── requirements.txt        # Pinned Python dependencies
├── data/transcripts/       # 50 .txt transcript files
├── src/
│   ├── config.py           # Central configuration
│   ├── ingest.py           # Document chunking + FAISS index builder
│   ├── retriever.py        # Similarity search on FAISS index
│   ├── rag_chain.py        # LangChain LCEL RAG pipeline
│   ├── prompt.py           # Prompt templates (primary + fallback)
│   └── validate_kb.py      # KB quality validation
├── tests/
│   └── test_rag.py         # Retrieval + end-to-end test suite
└── vectorstore/            # Persisted FAISS index (auto-generated)
```

---

## Quick Start

### Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.com)** installed and running

### Setup

```bash
# 1. Pull the required models
ollama pull gpt-oss:20b
ollama pull nomic-embed-text

# 2. Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 3. Generate the knowledge base (50 transcripts)
python generate_kb.py

# 4. Ingest KB into FAISS vector store
python -m src.ingest
```

### Run

```bash
# CLI mode
python app.py

# Web UI mode
streamlit run app_ui.py
```

### Test

```bash
pytest tests/ -v
```

---

## Sample Queries

| Query | Expected Category |
|---|---|
| "What questions do new home loan customers commonly ask?" | Home Loan |
| "How should I handle a customer asking about credit card annual fees?" | Credit Card |
| "What documents are needed for a personal loan?" | Personal Loan |
| "How do I help a customer who forgot their internet banking password?" | Internet Banking / ATM |

---

## UI Preview

![Streamlit Web UI](./UI_Snippet.png)

---

## Known Limitations

| Limitation | Mitigation |
|---|---|
| Hallucination risk | Anti-hallucination prompt instructions; low temperature (0.2) |
| KB staleness | Add date-based filtering; flag old documents |
| No conversation memory | Add `ConversationBufferMemory` for multi-turn support |
| Local-only deployment | Migrate to cloud LLM API + managed vector DB for production |
| Evaluation subjectivity | Integrate RAGAS framework for automated scoring |

> For a detailed analysis of all limitations and the full solution design, see the **[Assignment Report](./Assignment_1_Report.md)**.

