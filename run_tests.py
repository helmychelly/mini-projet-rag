from src.config import TOP_K
from src.indexer import load_vector_store
from src.rag_pipeline import generate_answer, retrieve_chunks

TEST_CASES = [
    (
        "T1 (explicite - RAGAS)",
        "What are the three quality aspects evaluated by RAGAS in its reference-free assessment?",
    ),
    (
        "T2 (explicite - HyDE)",
        "How does HyDE (Hypothetical Document Embeddings) work for zero-shot dense retrieval?",
    ),
    (
        "T3 (multi-passages - Prompt Catalog)",
        "Explain the Flipped Interaction Pattern and the Persona Pattern described in the Prompt Pattern Catalog.",
    ),
    (
        "T4 (reformulation)",
        "Why does RAGAS avoid relying on human-annotated reference answers when assessing a RAG pipeline?",
    ),
    (
        "T5 (absente)",
        "Quel est le prix officiel d'un billet de train TGV Paris-Lyon en janvier 2026 ?",
    ),
]


def main() -> None:
    index, chunks, meta = load_vector_store()
    print(f"Index stats: {meta}\n")

    for label, question in TEST_CASES:
        print("=" * 90)
        print(f"{label} | Question: {question}")
        retrieved = retrieve_chunks(question, index, chunks, top_k=TOP_K)
        print("Top-k retrieved:")
        for item in retrieved:
            print(
                f"  - #{item['rank']} {item['chunk_id']} | {item['source']} (p. {item['page']}) | score={item['score']:.4f}"
            )
        result = generate_answer(question, retrieved)
        print(f"Insufficient info: {result['insufficient_info']}")
        print(f"Sources: {result['sources']}")
        print(f"Answer:\n{result['answer']}\n")


if __name__ == "__main__":
    main()
