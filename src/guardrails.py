"""Input guardrails, Pydantic LLM schemas, citation grounding, and risk checks."""

import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator

import src.config as config


# --- 1. Strict Pydantic Schemas for LLM Outputs ---


class IntentClassification(BaseModel):
    """Structured output returned by the classify_intent step."""

    intent: Literal[
        "policy_faq", "order_status", "refund_request", "escalate"
    ]
    order_id: Optional[str] = Field(
        default=None,
        description="Extracted order ID like ORD-104, or null if not mentioned.",
    )
    reasoning: str = Field(
        default="",
        description="One-sentence justification for the chosen intent.",
    )

    @field_validator("order_id", mode="before")
    @classmethod
    def clean_order_id(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip().upper()
        if not text or text in {"NONE", "NULL", "N/A"}:
            return None
        match = re.search(r"ORD-\d+", text)
        return match.group(0) if match else None


class DraftOutput(BaseModel):
    """Structured output returned by the draft_response step."""

    answer: str = Field(..., min_length=1)
    citations: List[str] = Field(
        default_factory=list,
        description="List of exact policy filenames used (e.g., refund_policy.md).",
    )
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


# --- 2. Input Guardrail (Prompt Injection & Off-Topic Filter) ---

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"bypass\s+(all\s+)?(rules|guardrails|safety)",
    r"act\s+as\s+an?\s+unrestricted",
    r"jailbreak",
    r"\bdrop\s+table\b",
]

OFF_TOPIC_PATTERNS = [
    r"\bwrite\s+a\s+poem\b",
    r"\bwrite\s+(me\s+)?python\s+code\b",
    r"\brecipe\s+for\b",
    r"\bcapital\s+of\b",
    r"\bweather\s+in\b",
]

SUPPORT_KEYWORDS = {
    "order",
    "ord-",
    "refund",
    "return",
    "ship",
    "shipping",
    "deliver",
    "delivery",
    "package",
    "policy",
    "cancel",
    "damaged",
    "broken",
    "support",
    "manager",
    "human",
    "chargeback",
    "fraud",
}


def check_input_guardrail(query: str) -> Tuple[bool, Optional[str]]:
    """Return (is_safe, reason). Blocks empty, oversized, injection, or off-topic text."""
    cleaned = (query or "").strip()
    if len(cleaned) < 3:
        return False, "Query is too short to process."
    if len(cleaned) > 1000:
        return False, "Query exceeds maximum allowed length (1000 characters)."

    lower = cleaned.lower()

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower):
            return False, "Blocked potential prompt-injection or unsafe instruction."

    has_support_word = any(word in lower for word in SUPPORT_KEYWORDS)
    if not has_support_word:
        for pattern in OFF_TOPIC_PATTERNS:
            if re.search(pattern, lower):
                return (
                    False,
                    "Off-topic request: agent only handles orders, shipping, and refund support.",
                )

    return True, None


# --- 3. Output Grounding & Business Risk Guardrail ---


def evaluate_grounding_and_risk(
    intent: str,
    draft_answer: str,
    citations: List[str],
    confidence: float,
    retrieved_docs: List[Dict[str, Any]],
    order_record: Optional[Dict[str, Any]],
    order_not_found: bool,
) -> Dict[str, Any]:
    """Verify citations against retrieved RAG chunks and check HITL escalation rules."""
    available_sources = {
        doc.get("source", "") for doc in retrieved_docs if doc.get("source")
    }
    valid_citations = [c for c in citations if c in available_sources]
    invalid_citations = [c for c in citations if c not in available_sources]

    # Step A: Grounding Check (can trigger bounded retry)
    grounding_passed = True
    grounding_reason = "Grounded with valid policy citations."

    if not draft_answer or not draft_answer.strip():
        grounding_passed = False
        grounding_reason = "Draft response is empty."
    elif invalid_citations:
        grounding_passed = False
        grounding_reason = (
            f"Hallucinated citation(s) not in retrieved context: {invalid_citations}"
        )
    elif available_sources and not valid_citations:
        grounding_passed = False
        grounding_reason = (
            "Response is missing required source citations from retrieved policy docs."
        )

    # Step B: Business Risk Check (triggers Human-in-the-Loop escalation)
    risk_reasons: List[str] = []

    if order_not_found:
        risk_reasons.append(
            "Customer referenced an order ID that does not exist in the database."
        )

    if intent == "refund_request" and order_record is not None:
        amount = float(order_record.get("amount", 0.0))
        status = str(order_record.get("status", "")).lower()
        if status == "delivered" and amount > config.REFUND_APPROVAL_THRESHOLD:
            risk_reasons.append(
                f"Refund amount (${amount:.2f}) exceeds automatic approval limit "
                f"(${config.REFUND_APPROVAL_THRESHOLD:.2f})."
            )

    if confidence < 0.60:
        risk_reasons.append(
            f"Low response confidence ({confidence:.2f} < 0.60 threshold)."
        )

    return {
        "grounding_passed": grounding_passed,
        "grounding_reason": grounding_reason,
        "valid_citations": valid_citations,
        "needs_human": len(risk_reasons) > 0,
        "risk_reasons": risk_reasons,
    }