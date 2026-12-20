from typing import Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_documents(
    pages: List[Dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict]:
    """Split extracted PDF pages into overlapping chunks with source, page, and chunk_id metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Dict] = []
    counter = 0

    for page_record in pages:
        pieces = splitter.split_text(page_record["text"])
        for piece in pieces:
            counter += 1
            chunks.append(
                {
                    "chunk_id": f"chunk_{counter:04d}",
                    "source": page_record["source"],
                    "page": page_record["page"],
                    "url": page_record.get("url", ""),
                    "char_count": len(piece),
                    "text": piece,
                }
            )

    return chunks
