# app.py
# ─────────────────────────────────────────────────────────────────────────────
# Bank Executive RAG Assistant — CLI Entry Point
# Usage: python app.py
# ─────────────────────────────────────────────────────────────────────────────

from src.rag_chain import run_query

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║       BANK EXECUTIVE RAG ASSISTANT — Powered by LangChain       ║
║        LLM: Ollama (gpt-oss:20b)  |  Embeddings: Nomic           ║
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
