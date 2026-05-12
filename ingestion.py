"""
ingestion.py
------------
Chunks papers, embeds them, and stores into ChromaDB.
This is the RAG store layer.
"""

import chromadb
from embeddings import embed_text
from fetcher import Paper
from config import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def get_or_create_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def ingest_papers(papers: list[Paper], collection: chromadb.Collection) -> None:
    """
    Chunk each paper, embed, and upsert into ChromaDB.
    Uses abstract if full_text is empty.
    """
    print(f"[ingestion] Ingesting {len(papers)} papers into ChromaDB...")

    all_docs, all_ids, all_metas, all_embeddings = [], [], [], []

    for paper in papers:
        source_text = paper.full_text if paper.full_text.strip() else paper.abstract
        chunks = _chunk_text(source_text, CHUNK_SIZE, CHUNK_OVERLAP)

        for i, chunk in enumerate(chunks):
            chunk_id = f"{paper.arxiv_id}_chunk_{i}"
            embedding = _embed(chunk)

            all_docs.append(chunk)
            all_ids.append(chunk_id)
            all_embeddings.append(embedding)
            all_metas.append({
                "chunk_id": chunk_id,
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "year": str(paper.year),
                "authors": ", ".join(paper.authors[:3]),
                "url": paper.url,
                "chunk_index": i,
            })

        # Batch upsert every 50 chunks to avoid memory spikes
        if len(all_ids) >= 50:
            _upsert_batch(collection, all_ids, all_docs, all_embeddings, all_metas)
            all_docs, all_ids, all_metas, all_embeddings = [], [], [], []

    if all_ids:
        _upsert_batch(collection, all_ids, all_docs, all_embeddings, all_metas)

    print(f"[ingestion] Done. Collection size: {collection.count()} chunks.")


def _upsert_batch(collection, ids, docs, embeddings, metas):
    collection.upsert(
        ids=ids,
        documents=docs,
        embeddings=embeddings,
        metadatas=metas,
    )


def _embed(text: str) -> list[float]:
    return embed_text(text)


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Simple recursive character splitter."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at sentence boundary
        if end < len(text):
            last_period = chunk.rfind(". ")
            if last_period > chunk_size // 2:
                end = start + last_period + 1

        chunks.append(text[start:end].strip())
        start = end - overlap

    return [c for c in chunks if c.strip()]
