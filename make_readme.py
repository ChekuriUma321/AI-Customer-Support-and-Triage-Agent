from pathlib import Path

readme = # AI Customer Support & Order Triage Agent

A production-style, multi-step **Agentic AI** backend built with **Python, LangGraph, Local RAG (ChromaDB), SQLite, Pydantic, and FastAPI**. The agent classifies customer support inquiries, retrieves company policy rules with source citations, queries order records through typed MCP-style tool contracts, retries ungrounded outputs, and pauses high-risk actions for **Human-in-the-Loop (HITL)** supervisor approval.

---

## Architecture & LangGraph Workflow

```mermaid
flowchart TD
    A[POST /triage] --> B[1. input_guardrail]
    B -->|Blocked: Injection / Off-Topic| H[7. finalize_response]
    B -->|Safe| C[2. classify_intent]
    C -->|escalate| G[6. human_review - interrupt]
    C -->|order_status / refund_request| D[3a. lookup_order - SQLite Tool]
    C -->|policy_faq| E[3b. retrieve_policy - ChromaDB RAG]
    D --> E
    E --> F[4. draft_response - Grounded LLM]
    F --> V[5. verify_grounding - Citations & Risk]
    V -->|Missing Citation & retries < 2| F
    V -->|Refund > $100 / Missing Order / Retries Exhausted| G
    V -->|Grounded & Low Risk| H
    G -->|POST /triage/thread_id/resume| H
    H --> Z[END + JSONL Trace Log]