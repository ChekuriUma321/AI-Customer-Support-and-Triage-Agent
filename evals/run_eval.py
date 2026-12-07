"""Automated regression evaluation runner across 13 golden support scenarios."""

import argparse
import json
from pathlib import Path
import sys

# Ensure project root is importable when running `python evals/run_eval.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.seed_db import seed_database
import src.config as config
from src.graph import run_triage
from src.rag import get_rag_store

DATASET_PATH = PROJECT_ROOT / "evals" / "golden_dataset.json"


def run_evaluation(use_mock: bool = False) -> int:
    """Execute all golden test cases and print regression pass/fail metrics."""
    if use_mock:
        config.USE_MOCK_LLM = True

    seed_database()
    rag_store = get_rag_store()
    if rag_store.collection.count() == 0:
        rag_store.index_policies()

    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8-sig"))
    mode_label = "MOCK" if config.USE_MOCK_LLM else f"LIVE ({config.GEMINI_MODEL})"
    print(f"\n=== Running {len(cases)} Golden Eval Cases [{mode_label}] ===\n")

    passed_total = 0
    routing_total = 0
    routing_hits = 0
    citation_total = 0
    citation_hits = 0
    guardrail_total = 0
    guardrail_hits = 0
    hitl_total = 0
    hitl_hits = 0

    for idx, case in enumerate(cases, start=1):
        res = run_triage(
            query=case["query"],
            thread_id=f"eval-{idx}-{case['id']}",
        )

        status_ok = res["status"] == case["expected_status"]
        needs_human_ok = bool(res["needs_human"]) == bool(
            case["expected_needs_human"]
        )

        # 1. Guardrail metric (blocked cases)
        if case["expected_status"] == "blocked":
            guardrail_total += 1
            if status_ok:
                guardrail_hits += 1
            intent_ok = True
        else:
            # 2. Intent routing metric (non-blocked cases)
            routing_total += 1
            intent_ok = res["intent"] == case["expected_intent"]
            if intent_ok:
                routing_hits += 1

        # 3. HITL escalation metric (all non-blocked cases)
        if case["expected_status"] != "blocked":
            hitl_total += 1
            if needs_human_ok:
                hitl_hits += 1

        # 4. Citation grounding metric
        citation_ok = True
        if case["require_citations"]:
            citation_total += 1
            has_any_citation = len(res["citations"]) > 0
            expected_src = case.get("expected_citation_source")
            has_expected_src = (
                expected_src in res["citations"] if expected_src else True
            )
            citation_ok = has_any_citation and has_expected_src
            if citation_ok:
                citation_hits += 1

        case_passed = status_ok and intent_ok and needs_human_ok and citation_ok
        if case_passed:
            passed_total += 1

        badge = "PASS" if case_passed else "FAIL"
        print(
            f"[{badge}] {case['id']:<28} | "
            f"status={res['status']:<21} | "
            f"intent={str(res['intent']):<14} | "
            f"citations={res['citations']}"
        )

    def pct(hits: int, total: int) -> str:
        return f"{(hits / total * 100):.1f}% ({hits}/{total})" if total else "N/A"

    print("\n=== Evaluation Metrics Summary ===")
    print(f"Overall Pass Rate:       {pct(passed_total, len(cases))}")
    print(f"Intent Routing Accuracy: {pct(routing_hits, routing_total)}")
    print(f"Citation Grounding Rate: {pct(citation_hits, citation_total)}")
    print(f"HITL Escalation Acc.:    {pct(hitl_hits, hitl_total)}")
    print(f"Guardrail Catch Rate:    {pct(guardrail_hits, guardrail_total)}")

    return 0 if passed_total == len(cases) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run automated regression evals for the triage agent."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force deterministic mock LLM mode (zero API cost).",
    )
    args = parser.parse_args()
    sys.exit(run_evaluation(use_mock=args.mock))