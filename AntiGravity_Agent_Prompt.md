# AntiGravity Agent Prompt — Bank Executive RAG System
### Prompting Strategy: Graph-of-Thought (GoT)
> **Why GoT over CoT?** This project has parallel workstreams (KB creation, config, and environment setup can happen simultaneously), converging dependencies (ingest must complete before retrieval works), and branching validation gates (each node must pass a test before downstream nodes begin). A linear chain cannot capture this. GoT maps the real dependency graph of the system.

---

## ═══ META-INSTRUCTION TO AGENT ═══

You are **AntiGravity**, an expert agentic software engineer. You will implement a production-quality, assignment-ready **Retrieval-Augmented Generation (RAG) system** for a Bank Executive assistant. You must follow the Graph-of-Thought plan below **precisely and completely**, node by node, respecting all dependency edges. At each node, reason explicitly before acting. Do not skip nodes. Do not hallucinate library APIs — verify from your knowledge before writing any import or function call.

**Target Environment:**
- Language: Python 3.10+
- LLM: Ollama (local, model: `llama3` or `mistral` — whichever is available)
- Embeddings: `nomic-embed-text` via Ollama
- Vector Store: FAISS (CPU)
- Framework: LangChain (`langchain`, `langchain-community`, `langchain-ollama`)
- Interface: CLI (terminal) with optional Streamlit UI

**Project Root:** `bank-rag-assistant/`

---

## ═══ GRAPH-OF-THOUGHT MAP ═══

```
[N0: Understand]
       │
       ├──────────────────────────────┐
       ▼                              ▼
[N1: Scaffold]               [N2: KB Generation]
       │                              │
       ▼                              ▼
[N3: Config]                 [N4: KB Validation]
       │                              │
       └──────────┬───────────────────┘
                  ▼
          [N5: Ingestion Pipeline]
                  │
                  ▼
          [N6: Verify Vector Store]
                  │
                  ▼
          [N7: Prompt Engineering]
                  │
                  ▼
          [N8: RAG Chain Assembly]
                  │
                  ▼
          [N9: CLI Entry Point]
                  │
                  ├─────────────────┐
                  ▼                 ▼
         [N10: Test Suite]   [N11: Streamlit UI]
                  │
                  ▼
         [N12: README + Report Notes]
```

**Dependency edges:**
- N1, N2 → can run in parallel after N0
- N3 depends on N1
- N4 depends on N2
- N5 depends on N3 AND N4 (both must complete)
- N6 depends on N5
- N7, N8, N9 are sequential after N6
- N10 and N11 are parallel after N9
- N12 is final, depends on N10

---

## ═══ NODE SPECIFICATIONS ═══

---

### NODE 0 — Understand the Domain
**Type:** Reasoning-only (no code output)

**Agent Reasoning Task:**

Before writing a single line of code, reason through the following:

1. **Domain:** A bank executive assistant needs to answer customer account-related questions by retrieving relevant past expert conversations.

2. **RAG purpose here:** The LLM alone cannot know the bank's specific procedures, customer patterns, or city-specific question trends. RAG grounds the LLM's answers in the bank's actual historical transcripts.

3. **What "retrieval" means here:** When a user asks *"What questions do new home loan customers commonly ask in this city?"*, the system should:
   - Embed the query
   - Search FAISS for transcripts about home loans
   - Feed those transcripts as context to the LLM
   - LLM synthesizes a professional answer

4. **Key design decision:** Chunk size matters. Each transcript can be 200–800 words. Chunking at 500 tokens with 50-token overlap preserves conversational context without losing turn boundaries.

5. **Confirm understanding:** The KB is a collection of `.txt` files, each containing one customer–executive dialogue. The system is stateless per query (no memory between separate runs, but can be extended).

**Gate:** Proceed to N1 and N2 only after this reasoning is complete.

---

### NODE 1 — Project Scaffolding
**Type:** File system operations

**Reasoning:** A clean modular structure separates concerns — ingestion, retrieval, prompting, and chain assembly are independent modules. This makes the assignment code reviewable, testable, and extensible.

**Action:** Create the following **exact** directory and file structure:

```
bank-rag-assistant/
│
├── data/
│   └── transcripts/          ← KB lives here (populated in N2)
│
├── vectorstore/              ← FAISS index stored here (created in N5)
│
├── src/
│   ├── __init__.py
│   ├── config.py             ← All constants, model names, paths
│   ├── ingest.py             ← Loads KB, creates FAISS index
│   ├── retriever.py          ← Loads FAISS, runs similarity search
│   ├── prompt.py             ← All prompt templates
│   └── rag_chain.py          ← Assembles retriever + prompt + LLM
│
├── app.py                    ← CLI entry point
├── app_ui.py                 ← Streamlit UI (optional)
├── requirements.txt
└── README.md
```

**Create all files now (empty with placeholder comments).** Fill them in subsequent nodes.

---

### NODE 2 — Knowledge Base Generation
**Type:** Content generation (50 synthetic transcripts)

**Reasoning:** The KB must be realistic, diverse, and dense enough that FAISS retrieval is non-trivial. Each transcript should represent a unique customer profile with a specific banking concern. Diversity across topics ensures the retrieval system is exercised for different query types.

**Action:** Generate exactly **50 transcript files** in `data/transcripts/`. Name them `call_001.txt` through `call_050.txt`.

**Topic distribution (mandatory):**
| Topic Cluster | File Range | Count |
|---|---|---|
| Home Loan | call_001 – call_010 | 10 |
| Personal Loan | call_011 – call_018 | 8 |
| Savings & Current Account | call_019 – call_025 | 7 |
| Credit Card | call_026 – call_032 | 7 |
| Fixed Deposit / RD | call_033 – call_038 | 6 |
| KYC & Document Issues | call_039 – call_043 | 5 |
| Internet Banking / ATM | call_044 – call_047 | 4 |
| NRI & Remittance | call_048 – call_050 | 3 |

**Each file MUST contain:**
1. A metadata header block (parseable by the ingestion pipeline)
2. The actual dialogue (minimum 8 turns)
3. A resolution note

**Mandatory format for every transcript file:**

```
TRANSCRIPT_ID: call_XXX
DATE: YYYY-MM-DD
CATEGORY: [e.g., Home Loan]
CUSTOMER_PROFILE: [e.g., First-time buyer, age 32, salaried, city: Mumbai]
RESOLUTION: [Resolved / Escalated / Pending]
---
Customer: [opening message]
Executive: [response]
Customer: [follow-up]
Executive: [response]
... (minimum 8 turns)
---
EXECUTIVE_NOTES: [brief post-call summary by the expert]
```

**Example — call_001.txt (Home Loan):**

```
TRANSCRIPT_ID: call_001
DATE: 2024-03-15
CATEGORY: Home Loan
CUSTOMER_PROFILE: First-time homebuyer, age 29, IT professional, salaried, Mumbai
RESOLUTION: Resolved

---
Customer: Hi, I want to know about home loans. I'm looking to buy a 2BHK flat in Andheri.

Executive: Good morning! I'd be happy to help. What is the approximate value of the property you're looking at?

Customer: Around 85 lakhs. I have about 15 lakhs saved as a down payment.

Executive: That's a good start. So you'd be looking at a loan of roughly 70 lakhs. May I ask your current monthly income?

Customer: I earn about 1.2 lakhs per month in hand after tax.

Executive: Great. Based on that, you'd likely be eligible for a loan in that range. Our current home loan interest rates start at 8.5% per annum for salaried individuals. The tenure can go up to 30 years.

Customer: What documents will I need to submit?

Executive: You'll need your last 3 months' salary slips, Form 16 for the last 2 years, 6 months' bank statements, PAN card, Aadhaar card, and the property documents once you finalize it.

Customer: How long does the approval process take?

Executive: Once all documents are submitted, we typically give in-principle approval within 3 to 5 working days. Full disbursement happens within 15 days after property verification.

Customer: Is there any processing fee?

Executive: Yes, there's a processing fee of 0.5% of the loan amount, which is non-refundable after the application is submitted. For a 70 lakh loan, that would be around 35,000 rupees.

Customer: Can my wife be a co-applicant?

Executive: Absolutely. Adding a co-applicant can even increase your eligibility. Her income will be considered too, which may allow a higher loan amount if needed.

Customer: That's helpful. What's the best way to apply?

Executive: You can apply online through our portal, or visit your nearest branch. I'd recommend starting online — it's faster and you can track status in real time.
---
EXECUTIVE_NOTES: Customer well-qualified for requested amount. Advised on co-applicant benefit. Likely to convert. Follow-up scheduled for document submission.
```

**Generate all 50 files following this exact format.** Vary the customer profile, city, income, concern, and resolution for each.

**Gate:** All 50 files must exist before N5 begins.

---

### NODE 3 — Configuration Module
**Type:** Code

**File:** `src/config.py`

**Reasoning:** Centralizing all constants prevents magic strings scattered across the codebase. The assignment evaluator can change model names or paths in one place.

**Write the following complete code:**

```python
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
LLM_MODEL       = "llama3"             # Pulled via: ollama pull llama3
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
```

---

### NODE 4 — KB Validation
**Type:** Reasoning + lightweight code

**Reasoning:** Before ingesting, verify:
1. All 50 files exist
2. Each file has the required header fields
3. No file is empty or malformed

**Write a validation script `src/validate_kb.py`:**

```python
# src/validate_kb.py
# Run this before ingestion to catch KB issues early

from pathlib import Path
from src.config import DATA_DIR, TRANSCRIPT_METADATA_FIELDS

def validate_kb():
    files = sorted(DATA_DIR.glob("call_*.txt"))
    print(f"Found {len(files)} transcript files.")

    errors = []
    for f in files:
        content = f.read_text(encoding="utf-8")
        for field in TRANSCRIPT_METADATA_FIELDS:
            if field + ":" not in content:
                errors.append(f"{f.name}: Missing field '{field}'")
        if "---" not in content:
            errors.append(f"{f.name}: Missing dialogue separator '---'")
        if content.count("Customer:") < 3:
            errors.append(f"{f.name}: Too few dialogue turns (< 3 Customer lines)")

    if errors:
        print("\n❌ Validation Errors:")
        for e in errors:
            print(f"  • {e}")
    else:
        print(f"\n✅ All {len(files)} transcripts passed validation.")

    return len(errors) == 0

if __name__ == "__main__":
    validate_kb()
```

**Gate:** Run this script. Only proceed to N5 if output is `✅ All 50 transcripts passed validation.`

---

### NODE 5 — Ingestion Pipeline
**Type:** Core implementation code

**File:** `src/ingest.py`

**Reasoning (critical — reason through each step):**

1. **Why parse metadata separately?** FAISS stores document text + metadata dict. If we store category and profile in metadata, we can filter later (e.g., "only home loan transcripts"). This is a retrieval quality enhancement worth mentioning in the report.

2. **Why RecursiveCharacterTextSplitter?** Transcripts have natural paragraph breaks. This splitter respects them before falling back to character splits. This preserves conversational turn context better than fixed-size splitting.

3. **Why chunk_overlap=50?** A question-answer exchange at a chunk boundary would be split. Overlap of 50 characters ensures the end of one turn bleeds into the next chunk, preventing context loss.

4. **Why persist FAISS to disk?** Rebuilding embeddings on every query would be prohibitively slow (50 files × embedding time). Persistence means ingestion is a one-time setup cost.

**Write the complete code:**

```python
# src/ingest.py
# ─────────────────────────────────────────────────────────────────────────────
# Loads all transcripts from DATA_DIR, splits, embeds, and saves FAISS index.
# Run once: python -m src.ingest
# ─────────────────────────────────────────────────────────────────────────────

import os
from pathlib import Path
from tqdm import tqdm

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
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
        from langchain.schema import Document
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
```

---

### NODE 6 — Verify Vector Store
**Type:** Validation + smoke test code

**File:** `src/retriever.py`

**Reasoning:** The retriever is the bridge between the vector store and the LLM. It must handle the case where the index doesn't exist (graceful error), and it must return document objects with metadata intact so the chain can cite sources.

**Write the complete code:**

```python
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
```

**Gate:** Run `python -m src.retriever`. If you see 5 results with source filenames printed, N6 passes. Proceed to N7.

---

### NODE 7 — Prompt Engineering
**Type:** Code + reasoning

**File:** `src/prompt.py`

**Reasoning (this node is critical for assignment marks):**

Three prompt engineering techniques are applied here, each with a justification:

**Technique 1 — Role Prompting**
> Telling the LLM it is an expert bank executive anchors its persona. Without this, the LLM may answer generically (like a Wikipedia article). With it, the LLM uses professional, empathetic banking language.

**Technique 2 — Grounded Generation with Context Window Injection**
> The retrieved transcripts are injected directly into the prompt. This is the RAG mechanism. The instruction "Base your answer ONLY on the context provided" is critical — it reduces hallucination by discouraging the LLM from using parametric memory for specific figures (interest rates, fees, etc.) that may be wrong.

**Technique 3 — Structured Output Instruction**
> Instructing the LLM to produce a structured response (bullet points, numbered lists) makes the answer more usable for the executive. This is a prompt-level formatting instruction.

**Write the complete code:**

```python
# src/prompt.py
# ─────────────────────────────────────────────────────────────────────────────
# Prompt templates for the Bank Executive RAG system.
# Techniques used: Role Prompting, Context Grounding, Structured Output
# ─────────────────────────────────────────────────────────────────────────────

from langchain.prompts import PromptTemplate


# ── Primary RAG Prompt ─────────────────────────────────────────────────────────
BANK_EXEC_PROMPT_TEMPLATE = """
You are a highly experienced bank executive with over 15 years of customer service expertise. 
You have deep knowledge of retail banking products including home loans, personal loans, 
credit cards, fixed deposits, savings accounts, and digital banking services.

You are helping a junior bank executive answer a customer-related question.
Your advice must be professional, accurate, empathetic, and practical.

─────────────────────────────────────────
CONTEXT FROM PAST EXPERT CONVERSATIONS:
─────────────────────────────────────────
{context}

─────────────────────────────────────────
QUESTION FROM THE JUNIOR EXECUTIVE:
─────────────────────────────────────────
{question}

─────────────────────────────────────────
INSTRUCTIONS:
─────────────────────────────────────────
1. Base your answer primarily on the context provided above.
2. If the context does not contain enough information, state that clearly — do NOT fabricate specific rates, fees, or policy details.
3. Structure your answer with clear headings or bullet points where appropriate.
4. If patterns appear across multiple conversations in the context, highlight them explicitly.
5. End with a practical "Tip for the Executive" based on what expert executives did in the transcripts.

YOUR ANSWER:
""".strip()

BANK_EXEC_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=BANK_EXEC_PROMPT_TEMPLATE
)


# ── Fallback Prompt (no context retrieved) ────────────────────────────────────
FALLBACK_PROMPT_TEMPLATE = """
You are a senior bank executive assistant. 
The knowledge base did not return relevant past conversations for this query.

Question: {question}

Please provide a general best-practice answer based on standard banking procedures.
Clearly state at the beginning: "Note: No matching transcripts were found. This is general guidance."

YOUR ANSWER:
""".strip()

FALLBACK_PROMPT = PromptTemplate(
    input_variables=["question"],
    template=FALLBACK_PROMPT_TEMPLATE
)


# ── Source Summary Prompt (optional, for citation feature) ─────────────────────
SOURCE_SUMMARY_TEMPLATE = """
Briefly summarize the key insight from this bank executive conversation transcript 
in 1-2 sentences. Focus on what the expert did well.

Transcript excerpt:
{transcript_excerpt}

Summary:
""".strip()

SOURCE_SUMMARY_PROMPT = PromptTemplate(
    input_variables=["transcript_excerpt"],
    template=SOURCE_SUMMARY_TEMPLATE
)
```

---

### NODE 8 — RAG Chain Assembly
**Type:** Core integration code

**File:** `src/rag_chain.py`

**Reasoning:** LangChain's LCEL (LangChain Expression Language) pipe (`|`) operator composes the chain declaratively. The chain is: Retriever → Format Docs → Prompt → LLM → String Output. This must also handle the fallback case where retrieval returns 0 or very low-confidence results.

**Write the complete code:**

```python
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
```

---

### NODE 9 — CLI Entry Point
**Type:** Application code

**File:** `app.py`

**Reasoning:** The CLI provides an interactive REPL loop. This lets the assignment evaluator run the system, type any query, and see real-time responses. It also prints source transcripts for transparency — a key RAG feature.

**Write the complete code:**

```python
# app.py
# ─────────────────────────────────────────────────────────────────────────────
# Bank Executive RAG Assistant — CLI Entry Point
# Usage: python app.py
# ─────────────────────────────────────────────────────────────────────────────

from src.rag_chain import run_query

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║       BANK EXECUTIVE RAG ASSISTANT — Powered by LangChain       ║
║          LLM: Ollama (Llama3)  |  Embeddings: Nomic             ║
║                  Vector DB: FAISS (local)                        ║
╚══════════════════════════════════════════════════════════════════╝
Type your question below. Type 'exit' or 'quit' to stop.
Type 'help' for sample queries.
"""

SAMPLE_QUERIES = """
Sample Queries:
  1. What questions do new home loan customers commonly ask in this city?
  2. How do expert executives handle customers who are confused about EMI calculations?
  3. What documents are commonly required for a personal loan application?
  4. How should I handle a customer who is unhappy with the processing fee?
  5. What do customers usually ask about credit card annual charges?
"""

def main():
    print(BANNER)

    while True:
        try:
            query = input("\n🏦 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if query.lower() == "help":
            print(SAMPLE_QUERIES)
            continue

        print("\n⏳ Searching knowledge base and generating response...\n")

        try:
            result = run_query(query, verbose=True)

            print("─" * 68)
            print("🤖 Assistant:\n")
            print(result["answer"])
            print("\n─" * 68)
            print(f"📁 Sources used: {', '.join(result['sources'])}")
            print("─" * 68)

        except FileNotFoundError as e:
            print(f"\n❌ Error: {e}")
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            raise


if __name__ == "__main__":
    main()
```

---

### NODE 10 — Test Suite
**Type:** Validation code

**File:** `tests/test_rag.py`

**Reasoning:** The assignment rubric explicitly requires evaluation methodology. These tests verify retrieval quality and response coherence for the 5 standard query types.

**Write the complete code:**

```python
# tests/test_rag.py
# ─────────────────────────────────────────────────────────────────────────────
# Evaluation suite for the Bank Executive RAG system.
# Covers: retrieval correctness, category matching, response non-emptiness
# ─────────────────────────────────────────────────────────────────────────────

import pytest
from src.retriever import retrieve
from src.rag_chain import run_query


TEST_QUERIES = [
    {
        "query":    "What questions do new home loan customers commonly ask in this city?",
        "expected_category": "Home Loan",
        "min_docs": 3
    },
    {
        "query":    "How should I handle a customer asking about credit card annual fees?",
        "expected_category": "Credit Card",
        "min_docs": 2
    },
    {
        "query":    "What documents are needed for a personal loan?",
        "expected_category": "Personal Loan",
        "min_docs": 2
    },
    {
        "query":    "How do I help a customer who forgot their internet banking password?",
        "expected_category": "Internet Banking / ATM",
        "min_docs": 1
    },
    {
        "query":    "What are common concerns for customers opening a fixed deposit?",
        "expected_category": "Fixed Deposit / RD",
        "min_docs": 2
    },
]


@pytest.mark.parametrize("test_case", TEST_QUERIES)
def test_retrieval_returns_enough_docs(test_case):
    docs = retrieve(test_case["query"])
    assert len(docs) >= test_case["min_docs"], (
        f"Expected at least {test_case['min_docs']} docs, got {len(docs)}"
    )


@pytest.mark.parametrize("test_case", TEST_QUERIES)
def test_retrieval_category_match(test_case):
    docs = retrieve(test_case["query"])
    categories = [d.metadata.get("CATEGORY", "") for d in docs]
    match = any(test_case["expected_category"] in cat for cat in categories)
    assert match, (
        f"Expected category '{test_case['expected_category']}' "
        f"not found in retrieved docs. Got: {categories}"
    )


@pytest.mark.parametrize("test_case", TEST_QUERIES[:2])  # Limit LLM calls in tests
def test_rag_chain_returns_nonempty_answer(test_case):
    result = run_query(test_case["query"], verbose=False)
    assert result["answer"], "RAG chain returned empty answer"
    assert len(result["answer"]) > 50, "Answer too short — likely a failure"
    assert result["sources"], "No sources returned"
```

---

### NODE 11 — Streamlit UI (Optional, for Bonus Marks)
**Type:** Application code

**File:** `app_ui.py`

```python
# app_ui.py
# Run with: streamlit run app_ui.py

import streamlit as st
from src.rag_chain import run_query

st.set_page_config(
    page_title="Bank Executive Assistant",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Bank Executive RAG Assistant")
st.caption("Powered by LangChain · Ollama · Nomic Embeddings · FAISS")

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This assistant uses **Retrieval-Augmented Generation (RAG)** to answer 
    banking queries by referencing past expert customer conversations.
    
    **Stack:**
    - LLM: Ollama (Llama3)
    - Embeddings: nomic-embed-text
    - Vector DB: FAISS
    - Framework: LangChain
    """)
    st.header("📋 Sample Queries")
    samples = [
        "What questions do new home loan customers commonly ask?",
        "How should I handle a customer asking about processing fees?",
        "What documents are needed for a personal loan?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state["query_input"] = s

query = st.text_input(
    "Ask a banking question:",
    placeholder="e.g., What questions do new home loan customers commonly ask?",
    key="query_input"
)

if st.button("🔍 Get Answer", type="primary") and query:
    with st.spinner("Searching knowledge base and generating response..."):
        result = run_query(query, verbose=False)

    st.success("Answer generated!")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("🤖 Assistant Response")
        st.markdown(result["answer"])

    with col2:
        st.subheader("📁 Sources Used")
        for src in result["sources"]:
            st.code(src)

        st.subheader("📄 Retrieved Excerpts")
        for i, doc in enumerate(result["docs"]):
            with st.expander(f"Excerpt {i+1} — {doc.metadata.get('source', 'N/A')}"):
                st.write(f"**Category:** {doc.metadata.get('CATEGORY', 'N/A')}")
                st.write(f"**Profile:** {doc.metadata.get('CUSTOMER_PROFILE', 'N/A')}")
                st.text(doc.page_content[:400] + "...")
```

---

### NODE 12 — Requirements & README
**Type:** Documentation

**File:** `requirements.txt`

```
langchain>=0.2.0
langchain-community>=0.2.0
langchain-ollama>=0.1.0
langchain-core>=0.2.0
faiss-cpu>=1.7.4
tqdm>=4.66.0
streamlit>=1.35.0
pytest>=8.0.0
```

**File:** `README.md`

```markdown
# Bank Executive RAG Assistant

## Assignment 1 — Architecting and Deploying LLMs

### Setup

1. Install Ollama: https://ollama.com
2. Pull required models:
   ollama pull llama3
   ollama pull nomic-embed-text

3. Install Python dependencies:
   pip install -r requirements.txt

4. Run KB ingestion (one-time):
   python -m src.ingest

5. Run the assistant:
   python app.py

6. (Optional) Run Streamlit UI:
   streamlit run app_ui.py

### Run Tests
   pytest tests/ -v

### Architecture
See design document for full RAG architecture diagram.
```

---

## ═══ FINAL AGENT CHECKLIST ═══

Before declaring the implementation complete, verify ALL of the following:

```
[ ] 50 transcript files exist in data/transcripts/ with correct format
[ ] python -m src.validate_kb  → prints ✅ All 50 passed
[ ] python -m src.ingest       → prints ✅ FAISS index saved
[ ] python -m src.retriever    → prints 5 retrieved docs with sources
[ ] python app.py              → interactive CLI works end-to-end
[ ] pytest tests/ -v           → all retrieval tests pass
[ ] streamlit run app_ui.py    → UI loads and returns answers
[ ] requirements.txt is complete
[ ] README.md is accurate
```

---

## ═══ KNOWN LIMITATIONS (Report Section) ═══

**Include this section verbatim in your assignment report:**

| Limitation | Description | Mitigation |
|---|---|---|
| Hallucination risk | LLM may invent interest rates or policy details | "ONLY use context" instruction in prompt reduces but doesn't eliminate this |
| Retrieval failure | Queries on rare topics may retrieve irrelevant docs | Increase KB size; add category-filter metadata retrieval |
| Latency | Embedding + FAISS search + LLM generation adds up | FAISS search is fast; LLM is the bottleneck; use quantized models |
| KB staleness | Transcripts may contain outdated rates/policies | Add date-based filtering; flag old documents |
| Context window limit | Llama3 has ~8K token context; 5 large transcripts may overflow | Reduce TOP_K or CHUNK_SIZE if this occurs |
| No conversation memory | Each query is stateless | Add LangChain ConversationBufferMemory for multi-turn support |
| Local-only deployment | Ollama runs on localhost only | For production: replace with Anthropic/OpenAI API + cloud vector DB |
| Evaluation subjectivity | Manual scoring of responses is subjective | Use RAGAS framework for automated Faithfulness, Relevance, Groundedness scores |

---

*End of AntiGravity Agent Prompt — Bank Executive RAG System*
*Prompt Strategy: Graph-of-Thought | Nodes: 13 | Edges: 15 | Expected implementation time: ~45–90 minutes*
