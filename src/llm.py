"""Gemini API wrapper (structured JSON outputs + retries) and deterministic mock mode."""

import re
import time
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel

import src.config as config
from src.guardrails import DraftOutput, IntentClassification

T = TypeVar("T", bound=BaseModel)


# --- 1. Live Gemini Structured Call with Retry/Backoff ---


def _call_gemini_structured(prompt: str, schema_cls: Type[T]) -> T:
    """Call Gemini API and validate the structured JSON response against a Pydantic model."""
    config.validate_llm_config()

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    last_error: Optional[Exception] = None

    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                ),
            )
            raw_text = (response.text or "").strip()
            return schema_cls.model_validate_json(raw_text)
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"Gemini API call failed after 3 attempts: {last_error}")


# --- 2. Deterministic Mock Helpers (Free, Fast, Reproducible Testing) ---


def _mock_classify_intent(query: str) -> IntentClassification:
    """Deterministic intent & order_id classifier for offline tests and evals."""
    lower = query.lower()
    order_match = re.search(r"\bORD-\d+\b", query, flags=re.IGNORECASE)
    order_id = order_match.group(0).upper() if order_match else None

    escalation_terms = [
        "lawyer",
        "legal",
        "lawsuit",
        "fraud",
        "chargeback",
        "human manager",
        "speak to a human",
        "talk to a human",
        "supervisor",
        "escalate",
    ]
    if any(term in lower for term in escalation_terms):
        return IntentClassification(
            intent="escalate",
            order_id=order_id,
            reasoning="Customer requested escalation or mentioned legal/fraud terms.",
        )

    policy_cues = [
        "policy",
        "how many days",
        "how long",
        "what is your",
        "when does",
        "shipping fee",
        "express shipping",
    ]
    if order_id is None and any(cue in lower for cue in policy_cues):
        return IntentClassification(
            intent="policy_faq",
            order_id=None,
            reasoning="General policy inquiry without a specific order ID.",
        )

    refund_terms = ["refund", "return", "money back", "damaged", "broken"]
    if any(term in lower for term in refund_terms):
        return IntentClassification(
            intent="refund_request",
            order_id=order_id,
            reasoning="Customer is requesting a refund or reporting a damaged item.",
        )

    if order_id is not None or any(
        term in lower for term in ["order", "status", "track", "where is"]
    ):
        return IntentClassification(
            intent="order_status",
            order_id=order_id,
            reasoning="Customer is asking for order status or tracking details.",
        )

    return IntentClassification(
        intent="policy_faq",
        order_id=None,
        reasoning="Defaulting to policy FAQ lookup.",
    )


def _mock_draft_response(
    query: str,
    intent: str,
    order_record: Optional[Dict[str, Any]],
    order_not_found: bool,
    retrieved_docs: List[Dict[str, Any]],
    retry_count: int,
) -> DraftOutput:
    """Deterministic grounded response generator with retry-test hooks."""
    sources: List[str] = []
    for doc in retrieved_docs:
        src = doc.get("source")
        if src and src not in sources:
            sources.append(src)

    # Test hooks so unit tests and verification gates can exercise the retry loop
    if "[SIMULATE_ALWAYS_UNCITED]" in query:
        return DraftOutput(
            answer="We have received your request and will review it.",
            citations=[],
            confidence=0.75,
        )
    if "[SIMULATE_UNCITED_ONCE]" in query and retry_count == 0:
        return DraftOutput(
            answer="Delivered items can be refunded within 14 days.",
            citations=[],
            confidence=0.85,
        )

    cite_tag = f"[{', '.join(sources)}]" if sources else ""

    if order_not_found:
        return DraftOutput(
            answer=(
                f"I could not locate that order ID in our database. Per our escalation "
                f"policy, this ticket requires human specialist verification {cite_tag}."
            ).strip(),
            citations=sources,
            confidence=0.90,
        )

    if intent == "refund_request" and order_record:
        oid = order_record["order_id"]
        item = order_record["item_name"]
        amount = float(order_record["amount"])
        status = order_record["status"]
        days = order_record.get("days_since_delivery")

        if status != "delivered":
            answer = (
                f"Order {oid} ({item}, ${amount:.2f}) is currently '{status}'. "
                f"Per company policy, only delivered orders are eligible for a refund "
                f"{cite_tag}."
            )
        elif days is not None and days > 14:
            answer = (
                f"Order {oid} ({item}, ${amount:.2f}) was delivered {days} days ago, "
                f"which is outside our 14-day automatic refund window. You may request "
                f"store credit or manager review if defective {cite_tag}."
            )
        elif amount > config.REFUND_APPROVAL_THRESHOLD:
            answer = (
                f"Order {oid} ({item}, ${amount:.2f}) was delivered {days} days ago and "
                f"qualifies for a refund review. Because the amount exceeds "
                f"${config.REFUND_APPROVAL_THRESHOLD:.2f}, a human supervisor must "
                f"approve this refund before processing {cite_tag}."
            )
        else:
            answer = (
                f"Order {oid} ({item}, ${amount:.2f}) was delivered {days} days ago and "
                f"is eligible for automatic refund approval under our 14-day, "
                f"${config.REFUND_APPROVAL_THRESHOLD:.2f} policy limit {cite_tag}."
            )
        return DraftOutput(answer=answer, citations=sources, confidence=0.92)

    if intent == "order_status" and order_record:
        oid = order_record["order_id"]
        item = order_record["item_name"]
        amount = float(order_record["amount"])
        status = order_record["status"]
        answer = (
            f"Order {oid} for {item} (${amount:.2f}) is currently '{status}'. "
            f"Standard shipping delivers within 3-5 business days after shipment, "
            f"and processing orders ship within 1-2 business days {cite_tag}."
        )
        return DraftOutput(answer=answer, citations=sources, confidence=0.92)

    # Policy FAQ fallback grounded directly in the top retrieved snippet
    snippet = (
        retrieved_docs[0]["text"].replace("\n", " ")[:260]
        if retrieved_docs
        else "No matching policy found."
    )
    answer = f"Based on our company policy: {snippet} {cite_tag}".strip()
    return DraftOutput(answer=answer, citations=sources, confidence=0.90)


# --- 3. Public Functions Called by LangGraph Nodes ---


def classify_user_intent(query: str) -> IntentClassification:
    """Classify the customer query into an intent and optional order_id."""
    if config.USE_MOCK_LLM:
        return _mock_classify_intent(query)

    prompt = (
        "You are a customer support triage classifier. Classify the customer message "
        "into exactly one intent:\n"
        "- policy_faq: general questions about refund, shipping, or escalation policies\n"
        "- order_status: checking order tracking or status\n"
        "- refund_request: asking for a refund, return, or reporting a damaged item\n"
        "- escalate: mentions legal action, fraud, chargebacks, or asks for a human manager\n\n"
        "Also extract any order ID matching format ORD-123 (or null if none).\n\n"
        f"Customer message: {query}"
    )
    return _call_gemini_structured(prompt, IntentClassification)


def draft_grounded_response(
    query: str,
    intent: str,
    order_record: Optional[Dict[str, Any]],
    order_not_found: bool,
    retrieved_docs: List[Dict[str, Any]],
    retry_count: int = 0,
    guardrail_feedback: Optional[str] = None,
) -> DraftOutput:
    """Generate a concise response strictly grounded in order data and retrieved policy chunks."""
    if config.USE_MOCK_LLM:
        return _mock_draft_response(
            query=query,
            intent=intent,
            order_record=order_record,
            order_not_found=order_not_found,
            retrieved_docs=retrieved_docs,
            retry_count=retry_count,
        )

    context_blocks = "\n\n".join(
        f"[Source: {doc['source']}]\n{doc['text']}" for doc in retrieved_docs
    )
    order_summary = (
        str(order_record)
        if order_record
        else ("ORDER_NOT_FOUND_IN_DB" if order_not_found else "No order lookup needed.")
    )
    feedback_note = (
        f"\nIMPORTANT CORRECTION FROM PREVIOUS ATTEMPT: {guardrail_feedback}\n"
        if guardrail_feedback
        else ""
    )

    prompt = (
        "You are an AI Customer Support Triage Agent. Answer the customer's question "
        "STRICTLY using the Order Record and Retrieved Policy Context below. Do NOT "
        "invent policies, fees, or dates.\n"
        "You MUST include the exact source filenames used in the `citations` list "
        "(for example: ['refund_policy.md']). If the policy context does not support "
        "an answer, set confidence below 0.5.\n"
        f"{feedback_note}\n"
        f"Customer Query: {query}\n"
        f"Intent: {intent}\n"
        f"Order Record: {order_summary}\n\n"
        f"Retrieved Policy Context:\n{context_blocks}\n"
    )
    return _call_gemini_structured(prompt, DraftOutput)