"""Structured JSONL execution tracer for debugging and auditing agent runs."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from src.config import TRACE_LOG_PATH


def make_trace_step(
    node: str,
    started_at: float,
    status: str = "ok",
    details: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a structured trace entry for a single LangGraph node execution."""
    latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "node": node,
        "status": status,
        "latency_ms": latency_ms,
        "details": details or {},
        "error": error,
    }


def write_run_trace(
    thread_id: str,
    query: str,
    outcome: str,
    trace: List[Dict[str, Any]],
    log_path: Optional[Path] = None,
) -> None:
    """Append one completed or paused agent run to logs/agent_trace.jsonl."""
    target = log_path or TRACE_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id,
        "query": query,
        "outcome": outcome,
        "step_count": len(trace),
        "total_latency_ms": round(
            sum(step.get("latency_ms", 0.0) for step in trace), 2
        ),
        "steps": trace,
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")