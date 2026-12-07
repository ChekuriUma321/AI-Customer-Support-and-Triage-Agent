"""FastAPI REST layer exposing the LangGraph Support & Order Triage Agent."""

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from data.seed_db import seed_database
import src.config as config
from src.db import init_db
from src.graph import resume_triage, run_triage
from src.rag import get_rag_store
from src.tools import tool_registry


# --- 1. Startup Lifespan (Zero-Bug Fresh-Clone Initialization) ---


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate config and ensure SQLite + ChromaDB are ready on startup."""
    config.validate_llm_config()

    if not config.DB_PATH.exists():
        seed_database()
    else:
        init_db()

    rag_store = get_rag_store()
    if rag_store.collection.count() == 0:
        rag_store.index_policies()

    yield


app = FastAPI(
    title="AI Customer Support & Order Triage Agent",
    description=(
        "Production-style LangGraph agent with RAG policy retrieval, "
        "MCP-style SQLite tools, guardrails, retries, and Human-in-the-Loop review."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --- 2. Request & Response Pydantic Models ---


class HealthResponse(BaseModel):
    status: str
    mode: str
    model: str
    tools_registered: int
    policy_chunks_indexed: int


class TriageRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=1200,
        examples=["My headphones in ORD-104 arrived damaged, please refund me."],
    )
    thread_id: Optional[str] = Field(
        default=None,
        description="Optional custom thread ID for tracking or HITL resume.",
        examples=["ticket-104"],
    )


class ResumeRequest(BaseModel):
    approved: bool = Field(
        ...,
        description="True to approve the escalated request, False to reject.",
        examples=[True],
    )
    note: str = Field(
        default="",
        max_length=500,
        description="Optional human supervisor note included in the final reply.",
        examples=["Verified damage photo; approved $249.99 refund."],
    )


class TriageResponse(BaseModel):
    status: str
    thread_id: str
    intent: Optional[str] = None
    order_id: Optional[str] = None
    response: str
    citations: List[str] = Field(default_factory=list)
    retry_count: int = 0
    needs_human: bool = False
    risk_reasons: List[str] = Field(default_factory=list)
    human_decision: Optional[Dict[str, Any]] = None
    interrupt_payload: Optional[Dict[str, Any]] = None
    trace: List[Dict[str, Any]] = Field(default_factory=list)


# --- 3. REST Endpoints ---


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Confirm API, LLM mode, tool registry, and RAG index are healthy."""
    rag_store = get_rag_store()
    return HealthResponse(
        status="ok",
        mode="mock" if config.USE_MOCK_LLM else f"live:{config.LLM_PROVIDER}",
        model=config.GEMINI_MODEL,
        tools_registered=len(tool_registry.list_tools()),
        policy_chunks_indexed=rag_store.collection.count(),
    )


@app.get("/tools", tags=["System"])
def list_registered_tools() -> Dict[str, Any]:
    """Inspect MCP-style JSON tool schemas available to the agent."""
    return {"tools": tool_registry.list_tools()}


@app.post("/triage", response_model=TriageResponse, tags=["Agent"])
def triage_ticket(payload: TriageRequest) -> TriageResponse:
    """Run a customer support query through the LangGraph triage workflow."""
    try:
        result = run_triage(query=payload.query, thread_id=payload.thread_id)
        return TriageResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Triage execution failed: {exc}"
        ) from exc


@app.post(
    "/triage/{thread_id}/resume",
    response_model=TriageResponse,
    tags=["Agent"],
)
def resume_human_review(
    thread_id: str, payload: ResumeRequest
) -> TriageResponse:
    """Resume a paused HITL workflow after human supervisor approval or rejection."""
    try:
        result = resume_triage(
            thread_id=thread_id,
            approved=payload.approved,
            note=payload.note,
        )
        return TriageResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Resume execution failed: {exc}"
        ) from exc