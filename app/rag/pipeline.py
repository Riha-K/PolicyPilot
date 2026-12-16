"""End-to-end RAG pipeline."""

from __future__ import annotations

from pathlib import Path

from app.config import settings
from app.rag.bm25 import BM25
from app.rag.embeddings import embed_query
from app.rag.generate import generate_answer
from app.rag.ingest import ensure_index, ingest_knowledge_base, ingest_paths
from app.rag.store import RetrievedChunk, VectorStore

RRF_K = 60  # standard Reciprocal Rank Fusion constant


class RAGPipeline:
    def __init__(self) -> None:
        self.store = VectorStore()
        self._bm25: BM25 | None = None
        self._bm25_meta: dict[str, tuple[str, str]] = {}
        self._bm25_count = -1

    def ensure_ready(self) -> dict:
        return ensure_index(self.store)

    def reindex(self) -> dict:
        self._bm25 = None
        return ingest_knowledge_base(self.store, clear=True)

    def ingest_file(self, path: Path) -> dict:
        self._bm25 = None
        return ingest_paths([path], store=self.store)

    def _keyword_index(self) -> BM25:
        """Build the BM25 index lazily; rebuild when the store size changes."""
        count = self.store.count()
        if self._bm25 is None or count != self._bm25_count:
            ids, docs, metas = self.store.all_documents()
            self._bm25 = BM25(ids, docs)
            self._bm25_meta = {
                cid: (doc, str(meta.get("source", "unknown")))
                for cid, doc, meta in zip(ids, docs, metas)
            }
            self._bm25_count = count
        return self._bm25

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self._retrieve(question, top_k)[0]

    def _retrieve(self, question: str, top_k: int | None = None) -> tuple[list[RetrievedChunk], float]:
        """Return (chunks, best dense cosine score).

        Hybrid mode fuses dense and BM25 rankings with Reciprocal Rank Fusion.
        Chunk scores stay cosine similarity so the refuse threshold keeps its meaning.
        """
        k = top_k or settings.top_k
        embedding = embed_query(question)
        if not settings.hybrid_search:
            dense = self.store.query(embedding, top_k=k)
            return dense, max((c.score for c in dense), default=-1.0)

        pool = k * 3
        dense = self.store.query(embedding, top_k=pool)
        best = max((c.score for c in dense), default=-1.0)
        keyword = self._keyword_index().search(question, top_k=pool)

        fused: dict[str, float] = {}
        for rank, chunk in enumerate(dense):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1 / (RRF_K + rank + 1)
        for rank, (cid, _) in enumerate(keyword):
            fused[cid] = fused.get(cid, 0.0) + 1 / (RRF_K + rank + 1)
        top_ids = sorted(fused, key=fused.get, reverse=True)[:k]

        by_id = {c.chunk_id: c for c in dense}
        missing = [cid for cid in top_ids if cid not in by_id]
        cosine = self.store.cosine_scores(missing, embedding)
        chunks: list[RetrievedChunk] = []
        for cid in top_ids:
            if cid in by_id:
                chunks.append(by_id[cid])
            else:
                text, source = self._bm25_meta.get(cid, ("", "unknown"))
                chunks.append(RetrievedChunk(text=text, source=source, chunk_id=cid, score=cosine.get(cid, 0.0)))
        return chunks, best

    def ask(self, question: str, top_k: int | None = None) -> dict:
        cleaned = (question or "").strip()
        if not cleaned:
            raise ValueError("question is empty")
        self.ensure_ready()
        chunks, best = self._retrieve(cleaned, top_k=top_k)
        weak = (not chunks) or best < settings.min_retrieval_score
        if weak:
            result = {
                "answer": (
                    "I do not have enough policy text to answer this. "
                    "The retrieved passages are too weakly related to the question. "
                    "Please rephrase, add a document to the knowledge base, or contact support."
                ),
                "backend": "retrieval-refuse",
                "fallback": False,
                "refused": True,
                "sources": [
                    {
                        "source": c.source,
                        "score": round(c.score, 4),
                        "snippet": c.text[:240],
                    }
                    for c in chunks
                ],
            }
        else:
            result = generate_answer(cleaned, chunks)
            result["refused"] = False
        result["top_k"] = top_k or settings.top_k
        result["chunk_count"] = self.store.count()
        result["best_score"] = None if not chunks else round(best, 4)
        return result

    def health(self) -> dict:
        return {
            "chunks": self.store.count(),
            "knowledge_base": str(settings.knowledge_base_dir),
            "chroma_dir": str(settings.chroma_dir),
            "embedding_model": settings.embedding_model,
            "retrieval": "hybrid (dense + BM25, RRF)" if settings.hybrid_search else "dense",
            "llm": f"ollama:{settings.ollama_model}",
        }
