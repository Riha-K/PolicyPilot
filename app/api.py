"""HTTP API for PolicyPilot. Same RAG pipeline as Streamlit, JSON in/out."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.rag.pipeline import RAGPipeline

_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    if _pipeline is None:
        raise RuntimeError("pipeline not started")
    return _pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    _pipeline = RAGPipeline()
    _pipeline.ensure_ready()
    yield
    _pipeline = None


app = FastAPI(
    title="PolicyPilot API",
    version="0.1.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=8)


class Source(BaseModel):
    source: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    backend: str
    refused: bool
    fallback: bool = False
    top_k: int
    chunk_count: int
    best_score: float | None
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    return get_pipeline().health()


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> dict:
    try:
        return get_pipeline().ask(body.question, top_k=body.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
