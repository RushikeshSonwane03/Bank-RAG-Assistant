# Individual Assignment 1 — Architecting and Deploying LLMs

**Job Selected:** 2. Bank Executive  
**Task:** Answer customers' account-related questions  
**Student Name:** Rushikesh Sonwane  
**Submission Date:** 8th March 2026

---

## 1. Introduction and GenAI Feasibility

### Job & Task Description

A bank executive's daily work involves answering a wide variety of customer queries — from home loan eligibility and credit card features to KYC requirements and internet banking issues. New executives often lack the experience to handle nuanced or complex questions confidently. They must learn from the approaches of senior, expert executives to provide accurate, empathetic, and policy-compliant responses.

### Can Generative AI Help?

**Assessment: (b) Mostly (80% or more)**

Generative AI, when combined with Retrieval-Augmented Generation (RAG), can address the majority of this task:

| What GenAI **CAN** Do | What GenAI **CANNOT** Do |
|---|---|
| Retrieve relevant past expert conversations for context | Handle real-time account operations (balance checks, fund transfers) |
| Synthesize advice from multiple expert transcripts | Access live banking systems or customer-specific account data |
| Provide structured, professional responses with best practices | Make binding policy decisions or override bank regulations |
| Identify common customer questions and patterns across categories | Exercise human empathy, especially in sensitive situations (bereavement, fraud) |
| Suggest talking points, required documents, and procedural steps | Guarantee 100% accuracy on interest rates and fees (these change frequently) |

### Why RAG Over Other Approaches?

| Approach | Suitability | Reasoning |
|---|---|---|
| **From scratch** | ❌ Not suitable | Requires enormous training data; no advantage over existing foundation models |
| **Fine-tuning** | ⚠️ Partially suitable | Would work but is expensive, requires retraining as KB updates, and overfits on small KB |
| **Prompting only** | ⚠️ Insufficient | Without context, the LLM would hallucinate specific bank policies and rates |
| **RAG (chosen)** | ✅ Best fit | Grounds answers in actual expert transcripts; KB can be updated without retraining; cost-effective |

**Potential risks of relying on GenAI vs. a human:**
- **Hallucination:** The LLM may state incorrect interest rates or fees even with context grounding.
- **Accountability:** A human executive bears professional responsibility; AI-generated advice may lack legal backing.
- **Edge cases:** Unusual queries (multi-currency NRI taxation, disputed transactions) may retrieve irrelevant context.
- **Customer trust:** Some customers may prefer human interaction for sensitive financial decisions.

---

## 2. Knowledge Base (KB) Design and Sample Queries

### KB Structure

The Knowledge Base consists of **50 curated transcripts** of past customer conversations conducted by expert bank executives. Each transcript is stored as a structured plain-text file with the following format:

```
TRANSCRIPT_ID: call_001
DATE: 2023-09-19
CATEGORY: Home Loan
CUSTOMER_PROFILE: Salaried IT professional, age 38, Bangalore
RESOLUTION: Resolved
---
Customer: I'm looking to buy a 2BHK flat. What is the current interest rate?

Executive: Our current home loan interest rates start at 8.5% per annum
for salaried individuals. The tenure can go up to 30 years.

Customer: What documents will I need to submit?

Executive: You'll need your last 3 months' salary slips, Form 16 ...
---
EXECUTIVE_NOTES: Addressed customer query regarding Home Loan. ...
```

### KB Coverage

The 50 transcripts span **8 banking categories** with intentional distribution to mirror real-world query frequency:

| Category | Transcript Count | Example Topics |
|---|---|---|
| Home Loan | 10 | Interest rates, documents, processing fees, co-applicants |
| Personal Loan | 8 | Emergency disbursement, prepayment, digital KYC |
| Savings & Current Account | 7 | Minimum balance, penalties, business accounts |
| Credit Card | 7 | Travel cards, annual fees, forex markup, reward points |
| Fixed Deposit / RD | 6 | FD rates, premature withdrawal, TDS, minor RD |
| KYC & Document Issues | 5 | Account freezing, video KYC, address change |
| Internet Banking / ATM | 4 | Password reset, failed ATM transactions |
| NRI & Remittance | 3 | NRE vs NRO, SWIFT transfers, account conversion |

### Metadata Fields

Each transcript includes structured metadata to enable filtered retrieval:

- **TRANSCRIPT_ID:** Unique identifier (e.g., `call_001`)
- **DATE:** Date of the conversation
- **CATEGORY:** Banking product/service category
- **CUSTOMER_PROFILE:** Demographics — profession, age, city
- **RESOLUTION:** Outcome — Resolved / Pending / Escalated

### Sample Queries

| # | Sample Query | Expected Category | Purpose |
|---|---|---|---|
| 1 | "What questions do new home loan customers commonly ask in this city?" | Home Loan | Pattern identification across transcripts |
| 2 | "How do expert executives handle customers confused about EMI calculations?" | Home Loan / Personal Loan | Best-practice extraction |
| 3 | "What documents are commonly required for a personal loan application?" | Personal Loan | Procedural knowledge retrieval |
| 4 | "How should I handle a customer unhappy with the processing fee?" | Home Loan / Credit Card | Conflict resolution strategies |
| 5 | "What do customers usually ask about credit card annual charges?" | Credit Card | FAQ generation from past conversations |

---

## 3. Overall GenAI Solution Design

### Architecture Overview

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────┐
│  User Query  │────▶│  Embedding Model │────▶│  FAISS      │
│  (CLI / UI)  │     │  (nomic-embed-   │     │  Vector DB  │
└──────────────┘     │   text)          │     │  (50 docs,  │
                     └──────────────────┘     │  ~350 chunks)│
                                              └──────┬──────┘
                                                     │ Top-5 similar chunks
                                                     ▼
                     ┌──────────────────┐     ┌─────────────┐
                     │  Prompt Template │◀────│  Retrieved  │
                     │  (Role + Context │     │  Documents  │
                     │   + Instructions)│     └─────────────┘
                     └────────┬─────────┘
                              │
                              ▼
                     ┌──────────────────┐     ┌─────────────┐
                     │  LLM             │────▶│  Structured │
                     │  (gpt-oss:20b    │     │  Answer +   │
                     │   via Ollama)    │     │  Sources    │
                     └──────────────────┘     └─────────────┘
```

### Component Breakdown

| Component | Technology | Role |
|---|---|---|
| **KB Storage** | Plain-text files (`.txt`) | 50 structured transcripts with metadata |
| **Embedding Model** | `nomic-embed-text` (via Ollama) | Converts text chunks into 768-dim vectors |
| **Vector Store** | FAISS (CPU) | Fast approximate nearest-neighbor similarity search |
| **Text Splitter** | `RecursiveCharacterTextSplitter` | Chunks documents (500 chars, 50 overlap) |
| **Retriever** | LangChain FAISS Retriever | Returns top-5 similar chunks per query |
| **Prompt** | LangChain `PromptTemplate` | Role prompting with context grounding |
| **LLM** | `gpt-oss:20b` (via Ollama, localhost) | Generates the final answer |
| **Pipeline** | LangChain LCEL (LangChain Expression Language) | Chains all components declaratively |
| **CLI** | Python `input()` loop | Interactive command-line interface |
| **Web UI** | Streamlit | Browser-based interface with sidebar + source display |

### RAG Pipeline Flow (LCEL Chain)

```python
rag_chain = (
    {
        "context":  retriever | format_docs,   # Retrieve + format
        "question": RunnablePassthrough()       # Pass query through
    }
    | BANK_EXEC_PROMPT                          # Fill prompt template
    | llm                                       # Generate answer
    | StrOutputParser()                         # Extract string output
)
```

### Method of Estimating Success

Success is evaluated across three dimensions:

1. **Retrieval Quality** — Do the retrieved documents match the expected category? (Automated via `test_retrieval_category_match`)
2. **Response Completeness** — Is the answer non-empty and sufficiently detailed? (Automated via `test_rag_chain_returns_nonempty_answer`)
3. **Factual Grounding** — Does the answer cite information from the provided context rather than hallucinating? (Manual review + prompt instruction enforcement)

The test suite (`tests/test_rag.py`) runs **12 parametrized test cases** covering retrieval volume, category accuracy, and end-to-end chain validation.

---

## 4. Prompt Engineering and RAG Effectiveness Enhancement

### Prompt Design Techniques

The system employs multiple prompt engineering strategies:

**a) Role Prompting**
```
You are a highly experienced bank executive with over 15 years of customer
service expertise. You have deep knowledge of retail banking products...
```
This establishes the persona and constrains the LLM's behavior to domain-specific responses.

**b) Context Grounding**
```
CONTEXT FROM PAST EXPERT CONVERSATIONS:
─────────────────────────────────────────
{context}
```
Retrieved transcripts are injected with structured headers (source file, category, customer profile, resolution status) so the LLM can weigh context appropriately.

**c) Anti-Hallucination Instructions**
```
If the context does not contain enough information, state that clearly
— do NOT fabricate specific rates, fees, or policy details.
```

**d) Structured Output Guidance**
```
Structure your answer with clear headings or bullet points.
If patterns appear across multiple conversations, highlight them explicitly.
End with a practical "Tip for the Executive" based on transcripts.
```

**e) Fallback Prompting**
When no relevant context is retrieved, a separate fallback prompt is activated:
```
The knowledge base did not return relevant past conversations for this query.
Clearly state at the beginning: "Note: No matching transcripts were found.
This is general guidance."
```

### RAG Optimization Techniques

| Technique | Implementation | Benefit |
|---|---|---|
| **Custom Chunking Separators** | `["\\n\\n", "\\n", "Customer:", "Executive:", " ", ""]` | Preserves dialogue turns as coherent units |
| **Metadata-Enriched Context** | Each retrieved chunk includes source, category, profile, resolution | LLM can weigh advice by resolution status and customer profile |
| **Metadata Stripping at Ingest** | Header fields removed before embedding; only dialogue is vectorized | Cleaner embeddings that focus on conversation content, not metadata |
| **Low Temperature (0.2)** | Reduces randomness in output | More factual, consistent answers for banking domain |
| **Top-K = 5** | Retrieves 5 chunks per query | Balances context richness with token budget |
| **Chunk Size = 500, Overlap = 50** | Moderate granularity with overlap | Captures enough context per chunk while avoiding truncation of key information |
| **KB Validation Script** | `validate_kb.py` checks metadata completeness, separator presence, dialogue count | Catches data quality issues before ingestion |

---

## 5. Solution Limitations

| # | Limitation | Impact | Mitigation Strategy |
|---|---|---|---|
| 1 | **Hallucination Risk** | LLM may invent interest rates, fees, or policy details not present in context | Anti-hallucination prompt instructions; low temperature (0.2) |
| 2 | **Retrieval Failure on Rare Topics** | Queries on uncommon topics (e.g., NRI taxation edge cases) may retrieve irrelevant documents | Increase KB coverage; add category-based metadata filtering |
| 3 | **Latency** | Embedding + FAISS search + LLM generation adds response time | FAISS search is sub-millisecond; LLM inference is the bottleneck; can use quantized models |
| 4 | **KB Staleness** | Transcripts may contain outdated interest rates or discontinued products | Implement date-based filtering; flag documents older than 6 months |
| 5 | **Context Window Limit** | 5 large transcript chunks may approach the model's context window limit | Reduce `TOP_K` or `CHUNK_SIZE` if truncation occurs |
| 6 | **No Conversation Memory** | Each query is stateless — no multi-turn follow-up capability | Add `ConversationBufferMemory` from LangChain for session persistence |
| 7 | **Local-Only Deployment** | Ollama runs on localhost; not accessible remotely | For production: migrate to cloud-hosted LLM API + managed vector DB (e.g., Pinecone) |
| 8 | **Evaluation Subjectivity** | Manual scoring of response quality is subjective and non-reproducible | Integrate RAGAS framework for automated Faithfulness, Relevance, and Groundedness scoring |
| 9 | **Total Cost of Ownership (TCO)** | Running a 20B-parameter model locally requires significant GPU/CPU resources | Use quantized model variants (e.g., Q4_K_M); consider API-based inference for cost optimization |
| 10 | **Single-Language Support** | System only handles English queries and transcripts | Multi-language support would require multilingual embeddings and translated KB |

---

## 6. Solution Development

### Project Structure

```
bank-rag-assistant/
├── app.py                  # CLI entry point
├── app_ui.py               # Streamlit web UI
├── generate_kb.py          # Synthetic KB generator (50 transcripts)
├── requirements.txt        # Python dependencies
├── data/
│   └── transcripts/        # 50 .txt transcript files (call_001 to call_050)
├── src/
│   ├── config.py           # Central configuration (models, paths, params)
│   ├── ingest.py           # Document loading, chunking, FAISS index building
│   ├── retriever.py        # FAISS index loading and similarity search
│   ├── rag_chain.py        # LangChain LCEL RAG pipeline assembly
│   ├── prompt.py           # Prompt templates (primary + fallback)
│   └── validate_kb.py      # KB quality validation script
├── tests/
│   └── test_rag.py         # Pytest evaluation suite (12 test cases)
└── vectorstore/
    └── faiss_index/        # Persisted FAISS index files
```

### Technology Stack

| Layer | Technology | Version |
|---|---|---|
| Language | Python | 3.10+ |
| LLM Framework | LangChain (LCEL) | ≥ 0.2.0 |
| LLM | gpt-oss:20b via Ollama | Latest |
| Embeddings | nomic-embed-text via Ollama | Latest |
| Vector Database | FAISS (CPU) | ≥ 1.7.4 |
| Web UI | Streamlit | ≥ 1.35.0 |
| Testing | Pytest | ≥ 8.0.0 |

### How to Run

```bash
# 1. Install Ollama and pull models
ollama pull gpt-oss:20b
ollama pull nomic-embed-text

# 2. Set up virtual environment
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 3. Generate and ingest KB
python generate_kb.py          # Creates 50 transcripts
python -m src.ingest           # Builds FAISS index

# 4. Run the assistant
python app.py                  # CLI mode
streamlit run app_ui.py        # Web UI mode

# 5. Run tests
pytest tests/ -v
```

### Streamlit Web UI

![Bank Executive RAG Assistant — Streamlit UI](./UI_Snippet.png)

### Practical Scenarios Covered

The system handles the following real-world banking scenarios:

1. **Home Loan Inquiries** — Interest rates, documentation, processing fees, co-applicant eligibility
2. **Personal Loan Applications** — Emergency disbursement, prepayment terms, digital KYC
3. **Account Management** — Minimum balance, penalties, business account opening
4. **Credit Card Services** — Travel cards, annual fees, foreign currency markup, reward redemption
5. **Fixed Deposits & RDs** — Interest rates, premature withdrawal, TDS, minor accounts
6. **KYC Compliance** — Account freezing/unfreezing, video KYC, address changes
7. **Digital Banking Issues** — Password reset, locked accounts, failed ATM transactions
8. **NRI Banking** — NRE vs NRO, SWIFT remittances, account conversion

---

## 7. Conclusion

This solution demonstrates a fully functional RAG-based GenAI assistant for bank executives. By grounding LLM responses in a curated knowledge base of 50 expert conversation transcripts, the system provides contextually relevant, professional advice while minimizing hallucination risks through careful prompt engineering and retrieval optimization.

The architecture is modular, the codebase is well-tested, and the system is deployable both as a CLI tool and a web application. Future enhancements include multi-turn conversation memory, automated evaluation with RAGAS, and cloud deployment for production use.

---

<!-- *Total word count: ~1,800 words (~5 A4 pages with normal formatting)* -->
