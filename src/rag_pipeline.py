from typing import Dict, List, Tuple
import faiss
import ollama
from src.config import EMBED_MODEL, LLM_MODEL, MIN_SIMILARITY_SCORE, TOP_K
from src.indexer import compute_embeddings

REFUSAL_MESSAGE = (
    "Information insuffisante dans le corpus documentaire : les documents fournis "
    "ne contiennent pas les éléments nécessaires pour répondre à cette question."
)

PROMPT_TEMPLATE = """You are an accurate documentary assistant specialized in Prompt Engineering and Retrieval-Augmented Generation (RAG).
Answer the user's question STRICTLY and ONLY from the context excerpts below.

Rules:
1. Do NOT use external knowledge or make assumptions beyond the context.
2. Cite your sources inline using the format [Source: <filename>, p. <page>].
3. If the context does not contain enough information to answer the question, reply ONLY with:
INSUFFICIENT_INFO
4. Answer clearly and concisely in the same language as the user's question (French or English).

Context:
{context}

Question: {question}

Answer:"""


def retrieve_chunks(
    query: str,
    index: faiss.IndexFlatIP,
    chunks: List[Dict],
    embed_model: str = EMBED_MODEL,
    top_k: int = TOP_K,
) -> List[Dict]:
    """Vectorize the query and retrieve the Top-k most similar chunks from FAISS."""
    query_vec = compute_embeddings([query], embed_model=embed_model)
    k = min(top_k, len(chunks))
    scores, indices = index.search(query_vec, k)

    results: List[Dict] = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
        if idx == -1:
            continue
        chunk = chunks[idx]
        results.append(
            {
                "rank": rank,
                "score": float(score),
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "url": chunk.get("url", ""),
                "text": chunk["text"],
            }
        )
    return results


def build_prompt(query: str, retrieved_chunks: List[Dict]) -> str:
    """Inject the retrieved chunks (with source/page metadata) and the question into PROMPT_TEMPLATE."""
    blocks = []
    for item in retrieved_chunks:
        header = (
            f"[Source: {item['source']}, p. {item['page']} | "
            f"{item['chunk_id']} | score={item['score']:.3f}]"
        )
        blocks.append(f"{header}\n{item['text']}")
    context_str = "\n\n---\n\n".join(blocks)
    return PROMPT_TEMPLATE.format(context=context_str, question=query)


def generate_answer(
    query: str,
    retrieved_chunks: List[Dict],
    llm_model: str = LLM_MODEL,
    min_score: float = MIN_SIMILARITY_SCORE,
) -> Dict:
    """Generate a grounded LLM response with citations or refuse cleanly if info is absent."""
    if not retrieved_chunks or max(c["score"] for c in retrieved_chunks) < min_score:
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "insufficient_info": True,
            "prompt": "",
        }

    prompt = build_prompt(query, retrieved_chunks)
    response = ollama.chat(
        model=llm_model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )
    raw_answer = response.message.content.strip()

    if "INSUFFICIENT_INFO" in raw_answer:
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "insufficient_info": True,
            "prompt": prompt,
        }

    seen = set()
    sources: List[Tuple[str, int]] = []
    for item in retrieved_chunks:
        key = (item["source"], item["page"])
        if key not in seen:
            seen.add(key)
            sources.append(key)

    return {
        "answer": raw_answer,
        "sources": sources,
        "insufficient_info": False,
        "prompt": prompt,
    }
