"""ChromaDB vector store helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_id: str
    score: float


class VectorStore:
    def __init__(self) -> None:
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self.collection.count())

    def clear(self) -> None:
        name = settings.collection_name
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(self, embedding: list[float], top_k: int | None = None) -> list[RetrievedChunk]:
        k = settings.top_k if top_k is None else top_k
        if self.count() == 0 or k < 1:
            return []
        k = min(k, self.count())
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        ids = (result.get("ids") or [[]])[0]

        out: list[RetrievedChunk] = []
        for doc, meta, dist, cid in zip(docs, metas, dists, ids):
            # cosine distance -> similarity-ish score
            score = 1.0 - float(dist) if dist is not None else 0.0
            out.append(
                RetrievedChunk(
                    text=doc or "",
                    source=str((meta or {}).get("source", "unknown")),
                    chunk_id=str(cid),
                    score=score,
                )
            )
        return out

    def all_documents(self) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        """Every stored chunk: ids, texts, metadata (used to build the BM25 index)."""
        if self.count() == 0:
            return [], [], []
        result = self.collection.get(include=["documents", "metadatas"])
        return (
            list(result.get("ids") or []),
            [d or "" for d in (result.get("documents") or [])],
            [m or {} for m in (result.get("metadatas") or [])],
        )

    def cosine_scores(self, ids: list[str], embedding: list[float]) -> dict[str, float]:
        """Cosine similarity between the query and the given stored chunks."""
        if not ids:
            return {}
        import numpy as np

        result = self.collection.get(ids=ids, include=["embeddings"])
        q = np.asarray(embedding, dtype=float)
        q_norm = np.linalg.norm(q) or 1.0
        out: dict[str, float] = {}
        for cid, emb in zip(result.get("ids") or [], result.get("embeddings") if result.get("embeddings") is not None else []):
            v = np.asarray(emb, dtype=float)
            out[str(cid)] = float(v @ q / ((np.linalg.norm(v) or 1.0) * q_norm))
        return out
