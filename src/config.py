DATA_DIR = "data"
INDEX_DIR = "vector_store"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"
TOP_K = 6
MIN_SIMILARITY_SCORE = 0.35

CORPUS_SOURCES = {
    "Prompt_Pattern_Catalog.pdf": {
        "title": "A Prompt Pattern Catalog to Enhance Prompt Engineering with ChatGPT",
        "url": "https://arxiv.org/pdf/2302.11382",
    },
    "HyDE_Zero_Shot_Retrieval.pdf": {
        "title": "Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)",
        "url": "https://arxiv.org/pdf/2212.10496",
    },
    "RAGAS_Evaluation_Framework.pdf": {
        "title": "Ragas: Automated Evaluation of Retrieval Augmented Generation",
        "url": "https://arxiv.org/pdf/2309.15217",
    },
}
