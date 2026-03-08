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
st.caption("Powered by LangChain · Ollama (gpt-oss:20b) · Nomic Embeddings · FAISS")

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This assistant uses **Retrieval-Augmented Generation (RAG)** to answer 
    banking queries by referencing past expert customer conversations.
    
    **Stack:**
    - LLM: Ollama (gpt-oss:20b)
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
