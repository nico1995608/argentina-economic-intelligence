"""Document ingestion: load, chunk, and store in vector DB."""
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader


CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def _load_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def get_collection(db_path: str = "./chroma_db", collection: str = "documents") -> chromadb.Collection:
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=db_path)
    return client.get_or_create_collection(collection, embedding_function=ef)


def ingest(paths: list[str], db_path: str = "./chroma_db", collection: str = "documents") -> int:
    """Ingest files into the vector store. Returns number of chunks added."""
    col = get_collection(db_path, collection)
    total = 0
    for p in paths:
        path = Path(p)
        if not path.exists():
            print(f"[warn] {p} not found, skipping")
            continue
        text = _load_file(path)
        chunks = _chunk_text(text)
        ids = [f"{path.stem}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": str(path), "chunk": i} for i in range(len(chunks))]
        col.add(documents=chunks, ids=ids, metadatas=metadatas)
        total += len(chunks)
        print(f"  Ingested {path.name} → {len(chunks)} chunks")
    return total
