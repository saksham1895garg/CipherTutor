"""FastAPI server exposing OOAD Tutor AI for local n8n integration."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import secrets
import threading
from fastapi import FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

from src.data.train_tokenizer import OOADTokenizer
from src.inference.generate import generate_answer, load_trained_model
from src.retrieval.tfidf_retriever import (
    TfidfCourseRetriever,
    build_grounded_prompt,
    format_citation,
)


DEFAULT_CHECKPOINT = "checkpoints/pretrain/best/model.weights.h5"
DEFAULT_CONFIG = "configs/project_config.json"
DEFAULT_TOKENIZER = "tokenizer/tokenizer.model"
DEFAULT_CHUNKS = "data/processed/chunks.jsonl"
DEFAULT_INDEX_DIR = "data/processed/retrieval_index"


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        examples=["What is the difference between aggregation and composition?"],
    )
    max_new_tokens: int = Field(default=96, ge=1, le=256)
    retrieval_top_k: int = Field(default=3, ge=0, le=10)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=1, le=200)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace only.")
        return cleaned


class SourceItem(BaseModel):
    source_id: str
    source_title: str
    chapter: str
    section: str
    book_page: int | None
    pdf_page: int
    citation: str
    cosine_similarity: float
    weighted_score: float
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    model_status: str
    warning: str


def _load_runtime_resources(app: FastAPI) -> None:
    """Load OOAD model, tokenizer, and retrieval index once at startup; never use random weights."""
    ckpt_path = Path(os.environ.get("OOAD_TUTOR_CHECKPOINT_PATH", DEFAULT_CHECKPOINT))
    cfg_path = Path(os.environ.get("OOAD_TUTOR_CONFIG_PATH", DEFAULT_CONFIG))
    tok_path = Path(os.environ.get("OOAD_TUTOR_TOKENIZER_PATH", DEFAULT_TOKENIZER))
    chunks_path = Path(os.environ.get("OOAD_TUTOR_CHUNKS_PATH", DEFAULT_CHUNKS))
    index_dir = Path(os.environ.get("OOAD_TUTOR_INDEX_DIR", DEFAULT_INDEX_DIR))

    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer model not found at '{tok_path}'.")
    if not chunks_path.exists():
        raise FileNotFoundError(f"Retrieval chunks not found at '{chunks_path}'.")

    model, cfg = load_trained_model(checkpoint_path=ckpt_path, config_path=cfg_path)
    tokenizer = OOADTokenizer(tok_path)
    retriever = TfidfCourseRetriever(chunks_path=chunks_path, index_dir=index_dir)
    retriever.load_or_build()

    app.state.model = model
    app.state.cfg = cfg
    app.state.tokenizer = tokenizer
    app.state.retriever = retriever
    app.state.inference_lock = threading.Lock()
    app.state.load_count = getattr(app.state, "load_count", 0) + 1


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_runtime_resources(app)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="OOAD Tutor AI Local API",
        version="0.2.0",
        description=(
            "An AI Learning Assistant for Object-Oriented Analysis and Design, grounded in "
            "Object-Oriented Modeling and Design with UML (2nd Edition) by Michael Blaha and James Rumbaugh."
        ),
        lifespan=lifespan,
    )

    @app.get("/health", summary="Check OOAD Tutor AI service and resource status")
    def health(request: Request) -> dict:
        state = request.app.state
        model_loaded = getattr(state, "model", None) is not None
        tokenizer_loaded = getattr(state, "tokenizer", None) is not None
        retriever = getattr(state, "retriever", None)
        retrieval_loaded = (
            retriever is not None
            and getattr(retriever, "vectorizer", None) is not None
            and getattr(retriever, "matrix", None) is not None
        )
        return {
            "status": "ok" if (model_loaded and tokenizer_loaded and retrieval_loaded) else "degraded",
            "project_name": "OOAD Tutor AI",
            "api_running": True,
            "model_loaded": model_loaded,
            "tokenizer_loaded": tokenizer_loaded,
            "retrieval_index_loaded": retrieval_loaded,
            "model_params": int(state.model.count_params()) if model_loaded else 0,
            "model_status": "pretrained_only_no_sft",
        }

    @app.post(
        "/chat",
        response_model=ChatResponse,
        summary="Answer an Object-Oriented Analysis and Design question with textbook citations",
    )
    def chat(
        payload: ChatRequest,
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> ChatResponse:
        expected_key = os.environ.get("OOAD_TUTOR_API_KEY", "")
        if not expected_key or not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
            )

        state = request.app.state
        model = getattr(state, "model", None)
        tokenizer = getattr(state, "tokenizer", None)
        retriever = getattr(state, "retriever", None)
        cfg = getattr(state, "cfg", None)
        if model is None or tokenizer is None or retriever is None or cfg is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model resources are not loaded.",
            )

        passages = (
            retriever.search(payload.question, top_k=payload.retrieval_top_k)
            if payload.retrieval_top_k > 0
            else []
        )
        context_length = cfg["model"]["context_length"]
        prompt, used_passages = build_grounded_prompt(
            question=payload.question,
            passages=passages,
            tokenizer=tokenizer,
            context_length=context_length,
            reserve_new_tokens=payload.max_new_tokens,
        )

        with state.inference_lock:
            answer = generate_answer(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                top_k=payload.top_k,
            )

        sources = [
            SourceItem(
                source_id=p["source_id"],
                source_title=p["source_title"],
                chapter=p.get("chapter", ""),
                section=p.get("section", ""),
                book_page=p.get("printed_book_page"),
                pdf_page=p["pdf_page"],
                citation=format_citation(p),
                cosine_similarity=round(float(p["cosine_similarity"]), 4),
                weighted_score=round(float(p["weighted_score"]), 4),
                excerpt=p["text"][:320],
            )
            for p in (used_passages or passages)
        ]

        return ChatResponse(
            answer=answer,
            sources=sources,
            model_status="pretrained_only_no_sft",
            warning=(
                "Experimental pretrained-only OOAD Tutor AI model (no SFT completed). "
                "Generated text may be incoherent; verify answers against the cited textbook sources."
            ),
        )

    return app


app = create_app()
