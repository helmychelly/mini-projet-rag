from pathlib import Path
import pandas as pd
import streamlit as st
from src.chunker import split_documents
from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBED_MODEL,
    INDEX_DIR,
    LLM_MODEL,
    MIN_SIMILARITY_SCORE,
    TOP_K,
)
from src.indexer import build_vector_store, load_vector_store
from src.loader import load_documents
from src.rag_pipeline import PROMPT_TEMPLATE, generate_answer, retrieve_chunks

st.set_page_config(
    page_title="Assistant Documentaire RAG — Prompt Engineering & IA",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        color: #f8fafc;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin: 0;
    }
    .source-pill {
        display: inline-block;
        background-color: #1e293b;
        color: #93c5fd;
        border: 1px solid #3b82f6;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.82rem;
        margin: 0.2rem 0.35rem 0.2rem 0;
        font-family: monospace;
    }
    .chunk-card {
        background-color: #0f172a;
        border-left: 4px solid #3b82f6;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">📚 Assistant Documentaire Intelligent (RAG)</div>
        <p class="hero-sub">
            Corpus : Prompt Engineering &amp; Retrieval-Augmented Generation (RAG) &nbsp;•&nbsp;
            Pipeline : PyPDF → LangChain Splitters → Ollama Embeddings → FAISS → Ollama LLM
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

PRESET_QUESTIONS = {
    "T1 (Explicite - RAGAS)": "What are the three quality aspects evaluated by RAGAS in its reference-free assessment?",
    "T2 (Explicite - HyDE)": "How does HyDE (Hypothetical Document Embeddings) work for zero-shot dense retrieval?",
    "T3 (Multi-passages - Prompt Catalog)": "Explain the Flipped Interaction Pattern and the Persona Pattern described in the Prompt Pattern Catalog.",
    "T4 (Reformulation)": "Why does RAGAS avoid relying on human-annotated reference answers when assessing a RAG pipeline?",
    "T5 (Hors corpus - Refus attendu)": "Quel est le prix officiel d'un billet de train TGV Paris-Lyon en janvier 2026 ?",
}


def init_state() -> None:
    defaults = {
        "messages": [],
        "pages": None,
        "doc_summaries": None,
        "chunks": None,
        "index": None,
        "index_meta": None,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "pending_query": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def refresh_corpus_preview() -> None:
    pages, doc_summaries = load_documents(DATA_DIR)
    chunks = split_documents(
        pages,
        chunk_size=int(st.session_state.chunk_size),
        chunk_overlap=int(st.session_state.chunk_overlap),
    )
    st.session_state.pages = pages
    st.session_state.doc_summaries = doc_summaries
    st.session_state.chunks = chunks


init_state()

if st.session_state.pages is None and Path(DATA_DIR).exists():
    try:
        refresh_corpus_preview()
    except Exception:
        pass

if st.session_state.index is None and Path(INDEX_DIR).exists():
    try:
        idx, loaded_chunks, meta = load_vector_store(INDEX_DIR)
        st.session_state.index = idx
        st.session_state.chunks = loaded_chunks
        st.session_state.index_meta = meta
    except Exception:
        pass

with st.sidebar:
    st.header("⚙️ Paramètres du Pipeline")
    embed_model = st.text_input("Modèle d'Embedding (Ollama)", value=EMBED_MODEL)
    llm_model = st.text_input("Modèle LLM (Ollama)", value=LLM_MODEL)
    top_k = st.slider("Top-k chunks récupérés", min_value=1, max_value=10, value=TOP_K)
    min_score = st.slider(
        "Seuil minimal de similarité",
        min_value=0.0,
        max_value=0.9,
        value=MIN_SIMILARITY_SCORE,
        step=0.05,
    )
    c_size = st.number_input(
        "chunk_size (caractères)", min_value=200, max_value=2000, value=CHUNK_SIZE, step=50
    )
    c_overlap = st.number_input(
        "chunk_overlap (caractères)", min_value=0, max_value=500, value=CHUNK_OVERLAP, step=25
    )
    st.session_state.chunk_size = int(c_size)
    st.session_state.chunk_overlap = int(c_overlap)

    st.divider()
    if st.button("🔨 Construire / Reconstruire l'index FAISS", use_container_width=True, type="primary"):
        with st.spinner("Chargement des PDF, chunking et vectorisation via Ollama..."):
            try:
                pages, doc_summaries = load_documents(DATA_DIR)
                chunks = split_documents(
                    pages, chunk_size=int(c_size), chunk_overlap=int(c_overlap)
                )
                index, meta = build_vector_store(
                    chunks, embed_model=embed_model, index_dir=INDEX_DIR
                )
                st.session_state.pages = pages
                st.session_state.doc_summaries = doc_summaries
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.index_meta = meta
                st.success(
                    f"Index FAISS prêt : {meta['num_vectors']} vecteurs (dim={meta['dimension']})"
                )
            except Exception as exc:
                st.error(
                    f"Erreur lors de l'indexation : {exc}\n\n"
                    f"Vérifiez qu'Ollama est démarré et que `{embed_model}` est téléchargé."
                )

    if st.button("🗑️ Effacer l'historique de session", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("🧪 Questions de test rapides")
    for label, preset_q in PRESET_QUESTIONS.items():
        if st.button(label, use_container_width=True):
            st.session_state.pending_query = preset_q

    st.divider()
    if st.session_state.index_meta:
        st.success(
            f"Index actif : {st.session_state.index_meta['num_vectors']} vecteurs "
            f"(dim={st.session_state.index_meta['dimension']})"
        )
    else:
        st.warning("Index non construit. Cliquez sur « Construire l'index FAISS ».")


def handle_question(question_text: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question_text})
    if st.session_state.index is None or st.session_state.chunks is None:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "Veuillez d'abord construire l'index FAISS dans la barre latérale.",
                "sources": [],
                "insufficient_info": True,
                "retrieved": [],
                "prompt": "",
            }
        )
        return

    retrieved = retrieve_chunks(
        question_text,
        st.session_state.index,
        st.session_state.chunks,
        embed_model=embed_model,
        top_k=top_k,
    )
    result = generate_answer(
        question_text,
        retrieved,
        llm_model=llm_model,
        min_score=min_score,
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "insufficient_info": result["insufficient_info"],
            "retrieved": retrieved,
            "prompt": result["prompt"],
        }
    )


# Top summary metrics row
m1, m2, m3, m4 = st.columns(4)
num_docs = len(st.session_state.doc_summaries) if st.session_state.doc_summaries else 0
num_pages = (
    sum(d["pages"] for d in st.session_state.doc_summaries)
    if st.session_state.doc_summaries
    else 0
)
num_chunks = len(st.session_state.chunks) if st.session_state.chunks else 0
num_vecs = (
    st.session_state.index_meta["num_vectors"] if st.session_state.index_meta else 0
)
m1.metric("Documents chargés", num_docs)
m2.metric("Pages totales", num_pages)
m3.metric("Chunks générés", num_chunks)
m4.metric("Vecteurs indexés (FAISS)", num_vecs)

tab_chat, tab_diag, tab_trace = st.tabs(
    [
        "💬 Assistant RAG (Q&A)",
        "🧪 Diagnostic Pipeline (Captures)",
        "📋 Traçabilité Fiche-Réponse",
    ]
)

with tab_chat:
    typed_query = st.chat_input("Posez votre question sur le corpus Prompt Engineering & RAG...")
    active_query = typed_query or st.session_state.pending_query
    if active_query:
        st.session_state.pending_query = None
        with st.spinner("Recherche sémantique (Top-k) et génération de la réponse..."):
            try:
                handle_question(active_query)
            except Exception as exc:
                st.error(
                    f"Erreur lors de l'exécution du pipeline RAG : {exc}\n\n"
                    f"Vérifiez qu'Ollama est lancé avec `{embed_model}` et `{llm_model}`."
                )

    if not st.session_state.messages:
        st.info(
            "Posez une question ci-dessous ou cliquez sur l'un des tests rapides (`T1`–`T5`) dans la barre latérale."
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                if msg.get("insufficient_info"):
                    st.warning(msg["content"])
                else:
                    st.markdown(msg["content"])

                if msg.get("sources"):
                    pills = "".join(
                        f'<span class="source-pill">📄 {src} — p. {pg}</span>'
                        for src, pg in msg["sources"]
                    )
                    st.markdown(f"**Sources utilisées :**<br>{pills}", unsafe_allow_html=True)

                if msg.get("retrieved"):
                    with st.expander("🔍 Diagnostic : Chunks récupérés (Top-k) & Prompt"):
                        for item in msg["retrieved"]:
                            st.markdown(
                                f"**Rang #{item['rank']}** | `{item['chunk_id']}` | "
                                f"`{item['source']}` (p. {item['page']}) | "
                                f"**Score cosinus :** `{item['score']:.4f}`"
                            )
                            st.text(item["text"])
                        if msg.get("prompt"):
                            st.markdown("**Extrait du prompt augmenté :**")
                            st.code(msg["prompt"][:1500], language="text")

with tab_diag:
    st.subheader("1. Corpus documentaire chargé (`src/loader.py :: load_documents`)")
    if st.session_state.doc_summaries:
        st.dataframe(
            pd.DataFrame(st.session_state.doc_summaries), use_container_width=True
        )
    else:
        st.info("Aucun document trouvé dans `data/`.")

    st.subheader("2. Extraction et prétraitement (`src/loader.py :: clean_text`)")
    if st.session_state.pages:
        page_idx = st.slider(
            "Choisir une page à inspecter",
            min_value=0,
            max_value=len(st.session_state.pages) - 1,
            value=min(1, len(st.session_state.pages) - 1),
        )
        sample_page = st.session_state.pages[page_idx]
        col_raw, col_clean = st.columns(2)
        with col_raw:
            st.caption(
                f"Texte brut extrait ({sample_page['source']}, p. {sample_page['page']})"
            )
            st.text_area(
                "raw",
                value=sample_page["raw_text"][:1200],
                height=240,
                label_visibility="collapsed",
            )
        with col_clean:
            st.caption("Texte nettoyé (NFKC + fusion des coupures de mots + espaces)")
            st.text_area(
                "clean",
                value=sample_page["text"][:1200],
                height=240,
                label_visibility="collapsed",
            )

    st.subheader("3. Chunking et métadonnées (`src/chunker.py :: split_documents`)")
    if st.session_state.chunks:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("chunk_size", f"{st.session_state.chunk_size}")
        k2.metric("chunk_overlap", f"{st.session_state.chunk_overlap}")
        k3.metric("Unité", "Caractères")
        k4.metric("Total chunks", len(st.session_state.chunks))

        st.markdown("**Exemples de chunks réels avec métadonnées :**")
        for sample in st.session_state.chunks[:2]:
            st.json(sample)

    st.subheader("4. Embeddings et indexation (`src/indexer.py :: build_vector_store`)")
    if st.session_state.index_meta:
        st.json(st.session_state.index_meta)
    else:
        st.info("Index non encore construit.")

with tab_trace:
    st.subheader("Correspondance directe avec la Fiche-Réponse")
    trace_rows = [
        {"Étape": "1. Corpus & chargement", "Fichier Python": "src/loader.py", "Fonction(s)": "load_documents()"},
        {"Étape": "2. Parsing & prétraitement", "Fichier Python": "src/loader.py", "Fonction(s)": "load_documents(), clean_text()"},
        {"Étape": "3. Chunking & métadonnées", "Fichier Python": "src/chunker.py", "Fonction(s)": "split_documents()"},
        {"Étape": "4. Embeddings", "Fichier Python": "src/indexer.py", "Fonction(s)": "compute_embeddings()"},
        {"Étape": "5. Indexation & stockage", "Fichier Python": "src/indexer.py", "Fonction(s)": "build_vector_store(), load_vector_store()"},
        {"Étape": "6. Retrieval (Top-k)", "Fichier Python": "src/rag_pipeline.py", "Fonction(s)": "retrieve_chunks()"},
        {"Étape": "7. Augmentation du prompt", "Fichier Python": "src/rag_pipeline.py", "Fonction(s)": "build_prompt(), PROMPT_TEMPLATE"},
        {"Étape": "8. Génération & refus hors-corpus", "Fichier Python": "src/rag_pipeline.py", "Fonction(s)": "generate_answer()"},
        {"Étape": "9. Interface & historique", "Fichier Python": "app.py", "Fonction(s)": "handle_question(), init_state()"},
    ]
    st.table(pd.DataFrame(trace_rows))
    st.markdown("**Template de prompt utilisé (`PROMPT_TEMPLATE`) :**")
    st.code(PROMPT_TEMPLATE, language="text")
