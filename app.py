"""FastAPI backend serving the Classical NLP Academic Assistant and X-Ray UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from nlp_engine.pipeline import ClassicalNLPPipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

pipeline = ClassicalNLPPipeline(data_dir=DATA_DIR)

app = FastAPI(
    title="Delta University AI — Classical NLP Academic Assistant",
    description=(
        "100% pure Python Classical NLP pipeline featuring Regex entity extraction, "
        "Levenshtein MED spell correction with DP backtracing, context-aware preprocessing, "
        "TF-IDF + MultinomialNB + Cosine Similarity classification, and formal DFA dialogue control."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: str = Field(default="default", min_length=1, max_length=128)


class ResetRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)


@app.get("/")
async def index() -> FileResponse:
    """Serve the interactive two-column web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Return engine readiness and dataset/model metadata."""
    return {
        "status": "ok",
        "intents_count": len(pipeline.classifier.classes_),
        "training_patterns_count": len(pipeline.classifier.train_labels),
        "tfidf_vocabulary_size": len(pipeline.classifier.vectorizer.vocabulary_),
        "spell_vocabulary_size": len(pipeline.spell_corrector.vocabulary),
        "courses_count": len(pipeline.course_list),
        "confidence_threshold": pipeline.classifier.confidence_threshold,
    }


@app.get("/api/courses")
async def list_courses() -> dict[str, Any]:
    """Return the structured university course catalog."""
    return {"courses": pipeline.course_list}


@app.get("/api/dfa")
async def get_dfa(session_id: str = "default") -> dict[str, Any]:
    """Inspect the formal DFA (Q, Sigma, delta, q0, F) and active session state."""
    dfa = pipeline.get_session_dfa(session_id)
    return dfa.formal_definition()


@app.post("/api/reset")
async def reset_session(payload: ResetRequest) -> dict[str, Any]:
    """Reset dialogue DFA state back to q0 = START for a session."""
    dfa_state = pipeline.reset_session(payload.session_id)
    return {"status": "reset", "session_id": payload.session_id, "dfa": dfa_state}


@app.post("/api/chat")
async def chat(payload: ChatRequest) -> dict[str, Any]:
    """Run the full Classical NLP pipeline on a user message and return reply + nlp_trace."""
    cleaned = payload.message.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    return pipeline.process_message(cleaned, session_id=payload.session_id)
