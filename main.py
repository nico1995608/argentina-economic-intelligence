"""
Argentina Economic Intelligence — RAG CLI

Usage:
  python main.py ingest docs/          # Index all files in a folder
  python main.py ingest report.pdf     # Index a single file
  python main.py ask "¿Cuál es la inflación proyectada?"
  python main.py ask "..." --top 8     # Use more context chunks
"""
import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def cmd_ingest(args):
    from rag.ingest import ingest

    paths = []
    for p in args.paths:
        path = Path(p)
        if path.is_dir():
            paths.extend(str(f) for f in path.rglob("*") if f.is_file() and f.suffix.lower() in {".pdf", ".txt", ".md"})
        else:
            paths.append(str(path))

    if not paths:
        print("No files found to ingest.")
        sys.exit(1)

    print(f"Ingesting {len(paths)} file(s)...")
    total = ingest(paths, db_path=args.db, collection=args.collection)
    print(f"\nDone. Total chunks stored: {total}")


def cmd_ask(args):
    from rag.retrieve import retrieve
    from rag.generate import answer

    print(f"\nBuscando contexto relevante...\n")
    chunks = retrieve(args.query, n_results=args.top, db_path=args.db, collection=args.collection)

    if not chunks:
        print("No se encontraron documentos relevantes. ¿Ingresaste documentos?")
        sys.exit(1)

    print(f"Fuentes usadas:")
    for c in chunks:
        print(f"  • {c['source']} (relevancia: {c['score']})")
    print(f"\nRespuesta:\n")
    answer(args.query, chunks, stream=True)


def main():
    parser = argparse.ArgumentParser(description="Argentina Economic Intelligence RAG")
    parser.add_argument("--db", default="./chroma_db", help="Vector DB path")
    parser.add_argument("--collection", default="documents", help="Collection name")

    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index documents")
    p_ingest.add_argument("paths", nargs="+", help="Files or directories to ingest")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("query", help="Your question")
    p_ask.add_argument("--top", type=int, default=5, help="Number of chunks to retrieve")
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
