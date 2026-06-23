"""Retrieve relevant chunks from the vector store."""
from .ingest import get_collection


def retrieve(query: str, n_results: int = 5, db_path: str = "./chroma_db", collection: str = "documents") -> list[dict]:
    """Return the top-n most relevant chunks for a query."""
    col = get_collection(db_path, collection)
    results = col.query(query_texts=[query], n_results=n_results)
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({"text": doc, "source": meta.get("source", ""), "score": round(1 - dist, 4)})
    return chunks
