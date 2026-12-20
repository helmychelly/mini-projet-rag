import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple
from pypdf import PdfReader
from src.config import CORPUS_SOURCES, DATA_DIR


def clean_text(text: str) -> str:
    """Clean extracted PDF text: normalize ligatures, rejoin hyphenated line breaks, and normalize whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents(data_dir: str = DATA_DIR) -> Tuple[List[Dict], List[Dict]]:
    """Load all PDF files in data_dir page by page, returning (pages, doc_summaries)."""
    folder = Path(data_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Le dossier '{data_dir}' est introuvable.")

    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"Aucun fichier PDF trouvé dans '{data_dir}'.")

    pages: List[Dict] = []
    doc_summaries: List[Dict] = []

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        raw_chars = 0
        clean_chars = 0
        source_info = CORPUS_SOURCES.get(pdf_path.name, {})

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = clean_text(raw_text)
            raw_chars += len(raw_text)
            clean_chars += len(cleaned)

            if cleaned:
                pages.append(
                    {
                        "source": pdf_path.name,
                        "url": source_info.get("url", ""),
                        "page": page_num,
                        "raw_text": raw_text,
                        "text": cleaned,
                    }
                )

        doc_summaries.append(
            {
                "document": pdf_path.name,
                "format": "PDF",
                "pages": len(reader.pages),
                "raw_chars": raw_chars,
                "clean_chars": clean_chars,
                "url": source_info.get("url", "N/A"),
            }
        )

    return pages, doc_summaries
