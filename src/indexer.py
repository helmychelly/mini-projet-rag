import json
from pathlib import Path
from typing import Dict, List, Tuple
import faiss
import numpy as np
import ollama
from src.config import EMBED_MODEL, INDEX_DIR


def compute_embeddings(
    texts: List[str],
    embed_model: str = EMBED_MODEL,
    batch_size: int = 32,
) -> np.ndarray:
    """Compute L2-normalized embedding vectors using Ollama."""
    vectors_list: List[List[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = ollama.embed(model=embed_model, input=batch)
        vectors_list.extend(response.embeddings)

    vectors = np.array(vectors_list, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def build_vector_store(
    chunks: List[Dict],
    embed_model: str = EMBED_MODEL,
    index_dir: str = INDEX_DIR,
) -> Tuple[faiss.IndexFlatIP, Dict]:
    """Create and persist a FAISS IndexFlatIP (cosine similarity) vector store from chunks."""
    if not chunks:
        raise ValueError("Impossible d'indexer : la liste de chunks est vide.")

    texts = [c["text"] for c in chunks]
    vectors = compute_embeddings(texts, embed_model=embed_model)
    num_vectors, dimension = vectors.shape

    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out_dir / "index.faiss"))
    with open(out_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    meta = {
        "embed_model": embed_model,
        "num_vectors": int(num_vectors),
        "dimension": int(dimension),
        "index_type": "FAISS IndexFlatIP (similarité cosinus via normalisation L2)",
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return index, meta


def load_vector_store(
    index_dir: str = INDEX_DIR,
) -> Tuple[faiss.IndexFlatIP, List[Dict], Dict]:
    """Load the saved FAISS index, chunk metadata, and index statistics."""
    out_dir = Path(index_dir)
    index_path = out_dir / "index.faiss"
    chunks_path = out_dir / "chunks.json"
    meta_path = out_dir / "meta.json"

    if not (index_path.exists() and chunks_path.exists() and meta_path.exists()):
        raise FileNotFoundError(
            f"Index vectoriel introuvable dans '{index_dir}'. Veuillez d'abord construire l'index."
        )

    index = faiss.read_index(str(index_path))
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return index, chunks, meta
