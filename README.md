# Assistant Documentaire RAG — Prompt Engineering & RAG

Application Python de Question-Réponse fondée sur le **Retrieval-Augmented Generation (RAG)**, permettant d'interroger un corpus scientifique dédié au **Prompt Engineering** et au **RAG** avec citations de sources et diagnostic complet du pipeline.

## Corpus documentaire (`data/`, 3 PDF — 38 pages)

1. `Prompt_Pattern_Catalog.pdf` (19 pages) — *A Prompt Pattern Catalog to Enhance Prompt Engineering with ChatGPT* — https://arxiv.org/pdf/2302.11382
2. `HyDE_Zero_Shot_Retrieval.pdf` (11 pages) — *Precise Zero-Shot Dense Retrieval without Relevance Labels* — https://arxiv.org/pdf/2212.10496
3. `RAGAS_Evaluation_Framework.pdf` (8 pages) — *Ragas: Automated Evaluation of Retrieval Augmented Generation* — https://arxiv.org/pdf/2309.15217

## Architecture & Traçabilité

* `src/config.py` — Paramètres globaux (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`, `EMBED_MODEL`, `LLM_MODEL`, `TOP_K=6`) et métadonnées sources.
* `src/loader.py` — `load_documents()`, `clean_text()` : chargement PDF (`pypdf`) et nettoyage (normalisation NFKC, réassemblage des mots coupés au saut de ligne, espaces).
* `src/chunker.py` — `split_documents()` : découpage via `RecursiveCharacterTextSplitter` avec métadonnées (`chunk_id`, `source`, `page`, `url`, `char_count`).
* `src/indexer.py` — `compute_embeddings()`, `build_vector_store()`, `load_vector_store()` : embeddings via Ollama (`nomic-embed-text`, 768 dimensions) et indexation `FAISS IndexFlatIP`.
* `src/rag_pipeline.py` — `retrieve_chunks()`, `build_prompt()`, `generate_answer()` : recherche Top-k, construction du prompt augmenté, génération via Ollama (`llama3.2:3b`) et refus explicite si l'information est absente du corpus.
* `app.py` — Interface Streamlit complète (Q&A avec historique, citations de pages, mode diagnostic, et tableau de traçabilité).
* `run_tests.py` — Script d'évaluation automatisée des 5 cas de test (`T1`–`T5`).

## Installation et lancement

1. Installer les dépendances Python :
   ```bash
   pip install -r requirements.txt
   ```
2. Installer Ollama et télécharger les modèles locaux :
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2:3b
   ```
3. Lancer l'interface Streamlit :
   ```bash
   streamlit run app.py
   ```
4. Dans la barre latérale, cliquer sur **Construire / Reconstruire l'index FAISS**, puis poser vos questions.
