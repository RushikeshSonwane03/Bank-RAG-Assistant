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
        "query":    "What is the interest rate for a 1-year FD?",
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
