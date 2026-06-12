# =============================================================================
# inspect_db.py
# Query and inspect the ChromaDB vector store directly.
# =============================================================================

import argparse
import os
import sys
from collections import Counter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _open_collection():
    import chromadb
    sys.path.insert(0, os.path.dirname(__file__))
    import config

    if not os.path.exists(config.DB_DIR) or not os.listdir(config.DB_DIR):
        print(f"\n[error] No ChromaDB found at '{config.DB_DIR}'.")
        print("Run ingestion first.\n")
        sys.exit(1)

    client = chromadb.PersistentClient(path=config.DB_DIR)

    try:
        col = client.get_collection("langchain")
    except Exception:
        print("\n[error] Collection 'langchain' not found.")
        print([c.name for c in client.list_collections()])
        sys.exit(1)

    return col, config


def _truncate(text: str, n: int = 400) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text[:n] + ("..." if len(text) > n else "")


def _print_chunk(meta: dict, doc: str, rank: str = "", distance: float = None):
    meta = meta or {}

    print(f"\n  {'─'*60}")
    if rank:
        sim = f"  similarity: {1 - distance:.3f}" if distance is not None else ""
        print(f"  Rank        : {rank}{sim}")

    print(f"  file_type   : {meta.get('file_type', 'n/a')}")
    print(f"  source      : {os.path.basename(meta.get('source', 'n/a'))}")

    if meta.get("content_type"):
        print(f"  content_type: {meta['content_type']}")
    if meta.get("video_file"):
        print(f"  video_file  : {meta['video_file']}")
    if meta.get("image_name"):
        w, h = meta.get("width", "?"), meta.get("height", "?")
        print(f"  image       : {meta['image_name']} ({w}x{h})")
    if meta.get("page_number"):
        print(f"  page        : {meta['page_number']}")

    print(f"  content     : {_truncate(doc)}")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def cmd_summary(col, file_type_filter=None, source_filter=None):
    result = col.get(include=["metadatas", "documents"])

    metas = result.get("metadatas") or []
    docs  = result.get("documents") or []

    print(f"\n{'='*60}")
    print(f"ChromaDB — {len(metas)} chunks")
    print(f"{'='*60}")

    type_counts = Counter(m.get("file_type", "unknown") for m in metas)

    for ft, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {ft:<25} {cnt}")

    rows = list(zip(metas, docs))

    if file_type_filter:
        rows = [(m, d) for m, d in rows if m.get("file_type") == file_type_filter]

    if source_filter:
        rows = [(m, d) for m, d in rows if source_filter.lower() in (m.get("source","").lower())]

    print(f"\nSample ({min(5, len(rows))}):")
    for m, d in rows[:5]:
        _print_chunk(m, d)


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------

def cmd_verify(col):
    result = col.get(include=["metadatas", "documents"])
    metas = result.get("metadatas") or []
    docs  = result.get("documents") or []

    videos = [(m, d) for m, d in zip(metas, docs) if m.get("file_type") == "pptx_video"]
    imgs   = [(m, d) for m, d in zip(metas, docs) if "image" in (m.get("file_type") or "")]

    print("\nMedia verification")
    print("="*50)

    print(f"Videos: {len(videos)}")
    print(f"Images: {len(imgs)}")

    if videos:
        _print_chunk(videos[0][0], videos[0][1])


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------

def cmd_search(col, config, query: str, n: int = 5, file_type: str = None):
    from langchain_huggingface import HuggingFaceEmbeddings

    print("\nSemantic search:", query)

    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    qvec = embeddings.embed_query(query)

    where = {"file_type": file_type} if file_type else None

    result = col.query(
        query_embeddings=[qvec],
        n_results=n,
        where=where,
        include=["metadatas", "documents", "distances"],
    )

    metas = (result.get("metadatas") or [[]])[0]
    docs  = (result.get("documents") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]

    for i, (m, d, dist) in enumerate(zip(metas, docs, dists), 1):
        _print_chunk(m, d, rank=f"#{i}", distance=dist)


# ---------------------------------------------------------------------------
# Query parser (FIXED)
# ---------------------------------------------------------------------------

def cmd_query(col, expr: str):
    print("\nFilter query:", expr)

    parts = [p.strip() for p in expr.split("AND")]

    where = {}
    for p in parts:
        if "=" not in p:
            print("Bad condition:", p)
            return
        k, v = p.split("=", 1)
        where[k.strip()] = v.strip()

    try:
        result = col.get(where=where, include=["metadatas", "documents"])
    except Exception as e:
        print("Query error:", e)
        return

    metas = result.get("metadatas") or []
    docs  = result.get("documents") or []

    print(f"{len(metas)} results\n")

    for m, d in list(zip(metas, docs))[:10]:
        _print_chunk(m, d)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--type")
    parser.add_argument("--file")
    parser.add_argument("--search")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--query")

    args = parser.parse_args()

    col, config = _open_collection()

    if args.verify:
        cmd_verify(col)
    elif args.query:
        cmd_query(col, args.query)
    elif args.search:
        cmd_search(col, config, args.search, args.n, args.type)
    else:
        cmd_summary(col, args.type, args.file)


if __name__ == "__main__":
    main()