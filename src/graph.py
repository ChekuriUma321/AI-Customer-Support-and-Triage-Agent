"""LangGraph StateGraph: branching, bounded retries, guardrails, and HITL interrupt/resume."""

import time
from typing import Any, Dict, List, Optional, TypedDict
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

import src.config as config
from src.guardrails import check_input_guardrail, evaluate_grounding_and_risk
from src.llm import classify_user_intent, draft_grounded_response
from src.logger import make_trace_step, write_run_trace
from src.tools import tool_registry


# --- 1. Typed Agent State ---


class TriageState(TypedDict):
    thread_id: str
    query: str
    input_blocked: bool
    intent: str
    order_id: Optional[str]
    order_record: Optional[Dict[str, Any]]
    order_not_found: bool
    retrieved_docs: List[Dict[str, Any]]
    draft_response: str
    citations: List[str]
    confidence: float
    retry_count: int
    guardrail_passed: bool
    guardrail_reason: str
    needs_human: bool
    risk_reasons: List[str]
    next_action: str
    human_decision: Optional[Dict[str, Any]]
    final_response: str
    trace: List[Dict[str, Any]]


def _append_trace(
    state: TriageState, step: Dict[str, Any]
) -> List[Dict[str, Any]]:
    return list(state.get("trace", [])) + [step]


# --- 2. LangGraph Node Functions ---


def input_guardrail_node(state: TriageState) -> Dict[str, Any]:
    """Node 1: Block prompt injection, empty, oversized, or off-topic queries."""
    started = time.perf_counter()
    is_safe, reason = check_input_guardrail(state["query"])

    if not is_safe:
        step = make_trace_step(
            node="input_guardrail",
            started_at=started,
            status="blocked",
            details={"reason": reason},
        )
        return {
            "input_blocked": True,
            "guardrail_passed": False,
            "guardrail_reason": reason or "Blocked by input guardrail.",
            "final_response": (
                "I cannot process that request. I can only assist with customer "
                "support questions regarding orders, shipping, and refund policies."
            ),
            "trace": _append_trace(state, step),
        }

    step = make_trace_step(node="input_guardrail", started_at=started, status="ok")
    return {
        "input_blocked": False,
        "trace": _append_trace(state, step),
    }


def classify_intent_node(state: TriageState) -> Dict[str, Any]:
    """Node 2: Classify customer intent and extract any order_id."""
    started = time.perf_counter()
    result = classify_user_intent(state["query"])

    step = make_trace_step(
        node="classify_intent",
        started_at=started,
        status="ok",
        details={
            "intent": result.intent,
            "order_id": result.order_id,
            "reasoning": result.reasoning,
        },
    )
    risk_reasons = list(state.get("risk_reasons", []))
    needs_human = state.get("needs_human", False)
    if result.intent == "escalate":
        needs_human = True
        risk_reasons.append(
            "Customer requested human escalation or mentioned legal/fraud terms."
        )

    return {
        "intent": result.intent,
        "order_id": result.order_id,
        "needs_human": needs_human,
        "risk_reasons": risk_reasons,
        "trace": _append_trace(state, step),
    }


def lookup_order_node(state: TriageState) -> Dict[str, Any]:
    """Node 3a: Fetch the customer's order via the typed SQLite tool."""
    started = time.perf_counter()
    order_id = state.get("order_id")

    if not order_id:
        step = make_trace_step(
            node="lookup_order",
            started_at=started,
            status="skipped",
            details={"reason": "No order_id found in query."},
        )
        return {
            "order_record": None,
            "order_not_found": False,
            "trace": _append_trace(state, step),
        }

    tool_res = tool_registry.execute("get_order", {"order_id": order_id})
    if tool_res["ok"]:
        step = make_trace_step(
            node="lookup_order",
            started_at=started,
            status="ok",
            details={
                "order_id": order_id,
                "order_status": tool_res["data"]["status"],
                "amount": tool_res["data"]["amount"],
            },
        )
        return {
            "order_record": tool_res["data"],
            "order_not_found": False,
            "trace": _append_trace(state, step),
        }

    step = make_trace_step(
        node="lookup_order",
        started_at=started,
        status="not_found",
        details={"order_id": order_id, "error": tool_res["error"]},
    )
    return {
        "order_record": None,
        "order_not_found": True,
        "trace": _append_trace(state, step),
    }


def retrieve_policy_node(state: TriageState) -> Dict[str, Any]:
    """Node 3b: Query the local ChromaDB RAG store via the typed tool registry."""
    started = time.perf_counter()
    tool_res = tool_registry.execute(
        "search_policies", {"query": state["query"], "top_k": 3}
    )

    docs = tool_res["data"]["matches"] if tool_res["ok"] and tool_res["data"] else []
    sources = sorted({d["source"] for d in docs})

    step = make_trace_step(
        node="retrieve_policy",
        started_at=started,
        status="ok" if tool_res["ok"] else "error",
        details={"chunks_retrieved": len(docs), "sources": sources},
        error=tool_res.get("error"),
    )
    return {
        "retrieved_docs": docs,
        "trace": _append_trace(state, step),
    }


def draft_response_node(state: TriageState) -> Dict[str, Any]:
    """Node 4: Draft a grounded response using order facts and retrieved policies."""
    started = time.perf_counter()
    feedback = (
        state["guardrail_reason"]
        if state.get("retry_count", 0) > 0 and not state.get("guardrail_passed", True)
        else None
    )

    draft = draft_grounded_response(
        query=state["query"],
        intent=state.get("intent", "policy_faq"),
        order_record=state.get("order_record"),
        order_not_found=state.get("order_not_found", False),
        retrieved_docs=state.get("retrieved_docs", []),
        retry_count=state.get("retry_count", 0),
        guardrail_feedback=feedback,
    )

    step = make_trace_step(
        node="draft_response",
        started_at=started,
        status="ok",
        details={
            "attempt": state.get("retry_count", 0) + 1,
            "citations": draft.citations,
            "confidence": draft.confidence,
        },
    )
    return {
        "draft_response": draft.answer,
        "citations": draft.citations,
        "confidence": draft.confidence,
        "trace": _append_trace(state, step),
    }


def verify_grounding_node(state: TriageState) -> Dict[str, Any]:
    """Node 5: Verify citations and risk rules; decide between retry, HITL, or finalize."""
    started = time.perf_counter()
    check = evaluate_grounding_and_risk(
        intent=state.get("intent", "policy_faq"),
        draft_answer=state.get("draft_response", ""),
        citations=state.get("citations", []),
        confidence=state.get("confidence", 0.0),
        retrieved_docs=state.get("retrieved_docs", []),
        order_record=state.get("order_record"),
        order_not_found=state.get("order_not_found", False),
    )

    retry_count = state.get("retry_count", 0)
    risk_reasons = list(check["risk_reasons"])

    if not check["grounding_passed"]:
        if retry_count < config.MAX_RETRIES:
            next_action = "retry"
            new_retry_count = retry_count + 1
            needs_human = False
        else:
            next_action = "human_review"
            new_retry_count = retry_count
            needs_human = True
            risk_reasons.append(
                f"Grounding failed after {config.MAX_RETRIES} retries: "
                f"{check['grounding_reason']}"
            )
    elif check["needs_human"]:
        next_action = "human_review"
        new_retry_count = retry_count
        needs_human = True
    else:
        next_action = "finalize"
        new_retry_count = retry_count
        needs_human = False

    step = make_trace_step(
        node="verify_grounding",
        started_at=started,
        status="ok" if check["grounding_passed"] else "retry_or_escalate",
        details={
            "grounding_passed": check["grounding_passed"],
            "reason": check["grounding_reason"],
            "next_action": next_action,
            "retry_count": new_retry_count,
            "risk_reasons": risk_reasons,
        },
    )
    return {
        "guardrail_passed": check["grounding_passed"],
        "guardrail_reason": check["grounding_reason"],
        "citations": check["valid_citations"],
        "retry_count": new_retry_count,
        "needs_human": needs_human,
        "risk_reasons": risk_reasons,
        "next_action": next_action,
        "trace": _append_trace(state, step),
    }


def human_review_node(state: TriageState) -> Dict[str, Any]:
    """Node 6: Pause execution via LangGraph interrupt() for human approval/rejection.

    CRITICAL: interrupt() is NEVER wrapped in try/except because LangGraph uses an
    internal interrupt signal to pause and checkpoint state cleanly.
    """
    started = time.perf_counter()

    review_payload = {
        "thread_id": state["thread_id"],
        "query": state["query"],
        "intent": state.get("intent"),
        "order_id": state.get("order_id"),
        "order_record": state.get("order_record"),
        "risk_reasons": state.get("risk_reasons", []),
        "proposed_response": state.get("draft_response", ""),
        "citations": state.get("citations", []),
        "instruction": (
            "Submit {'approved': true/false, 'note': '...'} via "
            "POST /triage/{thread_id}/resume to continue."
        ),
    }

    # Execution pauses here on the first run and resumes with the human's payload
    decision = interrupt(review_payload)

    approved = bool(decision.get("approved", False)) if isinstance(decision, dict) else False
    note = str(decision.get("note", "")).strip() if isinstance(decision, dict) else ""

    db_update_result = None
    order_record = state.get("order_record")
    if state.get("intent") == "refund_request" and order_record:
        target_status = "refund_approved" if approved else "refund_rejected"
        db_update_result = tool_registry.execute(
            "update_order_status",
            {"order_id": order_record["order_id"], "new_status": target_status},
        )
        if db_update_result["ok"]:
            order_record = db_update_result["data"]

    if approved:
        status_msg = "Your request has been approved by a human support supervisor."
    else:
        status_msg = "Your request was reviewed by a human support supervisor and could not be approved."

    if note:
        final_text = f"{status_msg} Reviewer note: {note}"
    elif state.get("draft_response"):
        final_text = f"{status_msg} Details: {state['draft_response']}"
    else:
        final_text = status_msg

    step = make_trace_step(
        node="human_review",
        started_at=started,
        status="approved" if approved else "rejected",
        details={
            "approved": approved,
            "note": note,
            "db_updated": bool(db_update_result and db_update_result["ok"]),
        },
    )
    return {
        "order_record": order_record,
        "human_decision": {"approved": approved, "note": note},
        "final_response": final_text,
        "trace": _append_trace(state, step),
    }


def finalize_response_node(state: TriageState) -> Dict[str, Any]:
    """Node 7: Finalize output text and flush the structured trace to logs/agent_trace.jsonl."""
    started = time.perf_counter()
    final_text = state.get("final_response") or state.get("draft_response") or (
        "Thank you for contacting support. A specialist will follow up shortly."
    )

    if state.get("input_blocked"):
        outcome = "blocked"
    elif state.get("human_decision") is not None:
        outcome = (
            "human_approved"
            if state["human_decision"].get("approved")
            else "human_rejected"
        )
    else:
        outcome = "completed"

    step = make_trace_step(
        node="finalize_response",
        started_at=started,
        status="ok",
        details={"outcome": outcome},
    )
    full_trace = _append_trace(state, step)

    write_run_trace(
        thread_id=state["thread_id"],
        query=state["query"],
        outcome=outcome,
        trace=full_trace,
    )
    return {
        "final_response": final_text,
        "trace": full_trace,
    }


# --- 3. Conditional Edge Routers ---


def route_after_input_guardrail(state: TriageState) -> str:
    return "finalize_response" if state.get("input_blocked") else "classify_intent"


def route_after_classify(state: TriageState) -> str:
    intent = state.get("intent", "policy_faq")
    if intent == "escalate":
        return "human_review"
    if intent in {"order_status", "refund_request"}:
        return "lookup_order"
    return "retrieve_policy"


def route_after_verify(state: TriageState) -> str:
    action = state.get("next_action", "finalize")
    if action == "retry":
        return "draft_response"
    if action == "human_review":
        return "human_review"
    return "finalize_response"


# --- 4. Graph Compilation & Public Execution Helpers ---


def build_triage_graph():
    """Compile the LangGraph StateGraph with an in-memory checkpointer for HITL."""
    workflow = StateGraph(TriageState)

    workflow.add_node("input_guardrail", input_guardrail_node)
    workflow.add_node("classify_intent", classify_intent_node)
    workflow.add_node("lookup_order", lookup_order_node)
    workflow.add_node("retrieve_policy", retrieve_policy_node)
    workflow.add_node("draft_response", draft_response_node)
    workflow.add_node("verify_grounding", verify_grounding_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("finalize_response", finalize_response_node)

    workflow.set_entry_point("input_guardrail")

    workflow.add_conditional_edges(
        "input_guardrail",
        route_after_input_guardrail,
        {
            "finalize_response": "finalize_response",
            "classify_intent": "classify_intent",
        },
    )
    workflow.add_conditional_edges(
        "classify_intent",
        route_after_classify,
        {
            "human_review": "human_review",
            "lookup_order": "lookup_order",
            "retrieve_policy": "retrieve_policy",
        },
    )

    workflow.add_edge("lookup_order", "retrieve_policy")
    workflow.add_edge("retrieve_policy", "draft_response")
    workflow.add_edge("draft_response", "verify_grounding")

    workflow.add_conditional_edges(
        "verify_grounding",
        route_after_verify,
        {
            "draft_response": "draft_response",
            "human_review": "human_review",
            "finalize_response": "finalize_response",
        },
    )
    workflow.add_edge("human_review", "finalize_response")
    workflow.add_edge("finalize_response", END)

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


triage_app = build_triage_graph()


def _format_graph_output(thread_id: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize LangGraph invoke output into a clean response dict for CLI and FastAPI."""
    interrupts = result.get("__interrupt__")
    if interrupts:
        first_interrupt = interrupts[0]
        payload = (
            first_interrupt.value
            if hasattr(first_interrupt, "value")
            else first_interrupt
        )
        write_run_trace(
            thread_id=thread_id,
            query=result.get("query", ""),
            outcome="awaiting_human_review",
            trace=result.get("trace", []),
        )
        return {
            "status": "awaiting_human_review",
            "thread_id": thread_id,
            "intent": result.get("intent"),
            "order_id": result.get("order_id"),
            "response": (
                "This ticket has been paused for human supervisor review."
            ),
            "citations": result.get("citations", []),
            "retry_count": result.get("retry_count", 0),
            "needs_human": True,
            "risk_reasons": result.get("risk_reasons", []),
            "interrupt_payload": payload,
            "trace": result.get("trace", []),
        }

    status = "blocked" if result.get("input_blocked") else "completed"
    return {
        "status": status,
        "thread_id": thread_id,
        "intent": result.get("intent"),
        "order_id": result.get("order_id"),
        "response": result.get("final_response", ""),
        "citations": result.get("citations", []),
        "retry_count": result.get("retry_count", 0),
        "needs_human": bool(result.get("needs_human", False)),
        "risk_reasons": result.get("risk_reasons", []),
        "human_decision": result.get("human_decision"),
        "interrupt_payload": None,
        "trace": result.get("trace", []),
    }


def run_triage(
    query: str, thread_id: Optional[str] = None
) -> Dict[str, Any]:
    """Start a new customer support triage run."""
    tid = thread_id or f"thread-{uuid.uuid4().hex[:8]}"
    initial_state: TriageState = {
        "thread_id": tid,
        "query": query,
        "input_blocked": False,
        "intent": "",
        "order_id": None,
        "order_record": None,
        "order_not_found": False,
        "retrieved_docs": [],
        "draft_response": "",
        "citations": [],
        "confidence": 0.0,
        "retry_count": 0,
        "guardrail_passed": True,
        "guardrail_reason": "",
        "needs_human": False,
        "risk_reasons": [],
        "next_action": "",
        "human_decision": None,
        "final_response": "",
        "trace": [],
    }
    run_config = {"configurable": {"thread_id": tid}}
    result = triage_app.invoke(initial_state, config=run_config)
    return _format_graph_output(tid, result)


def resume_triage(
    thread_id: str, approved: bool, note: str = ""
) -> Dict[str, Any]:
    """Resume a paused HITL thread using LangGraph Command(resume=...)."""
    run_config = {"configurable": {"thread_id": thread_id}}
    snapshot = triage_app.get_state(run_config)
    if not snapshot or not snapshot.next:
        raise ValueError(
            f"No paused human-review workflow found for thread_id '{thread_id}'."
        )

    result = triage_app.invoke(
        Command(resume={"approved": approved, "note": note}),
        config=run_config,
    )
    return _format_graph_output(thread_id, result)