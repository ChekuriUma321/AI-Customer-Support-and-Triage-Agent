"""Unit tests for SQLite helpers, MCP-style ToolRegistry, and local RAG retrieval."""

from pathlib import Path

from data.seed_db import seed_database
from src.db import get_order_by_id, update_order_status
from src.rag import PolicyRAGStore, chunk_text
from src.tools import tool_registry


def test_sqlite_select_and_update_isolated(tmp_path: Path) -> None:
    """Verify parameterized SQLite SELECT and UPDATE work on an isolated DB."""
    temp_db = tmp_path / "test_orders.db"
    count = seed_database(db_path=temp_db)
    assert count == 8

    order = get_order_by_id("ORD-104", db_path=temp_db)
    assert order is not None
    assert order["item_name"] == "Noise-Cancelling Headphones"
    assert order["amount"] == 249.99

    updated = update_order_status("ORD-104", "refund_approved", db_path=temp_db)
    assert updated is not None
    assert updated["status"] == "refund_approved"

    assert get_order_by_id("ORD-999", db_path=temp_db) is None


def test_tool_registry_schemas_and_validation() -> None:
    """Verify MCP-style tool listing, input normalization, and bad-input blocking."""
    seed_database()

    tool_names = [t["name"] for t in tool_registry.list_tools()]
    assert set(tool_names) == {
        "get_order",
        "update_order_status",
        "search_policies",
    }

    # Lowercase order ID should auto-normalize to ORD-101
    ok_res = tool_registry.execute("get_order", {"order_id": "ord-101"})
    assert ok_res["ok"] is True
    assert ok_res["data"]["order_id"] == "ORD-101"

    # SQL injection attempt must be rejected by Pydantic regex pattern
    bad_res = tool_registry.execute(
        "get_order", {"order_id": "ORD-101; DROP TABLE orders"}
    )
    assert bad_res["ok"] is False
    assert "Invalid tool arguments" in bad_res["error"]

    # Unknown tool returns clean structured error
    unknown = tool_registry.execute("delete_database", {})
    assert unknown["ok"] is False
    assert "Unknown tool" in unknown["error"]


def test_chunk_text_overlap_and_in_memory_rag() -> None:
    """Verify chunker produces non-empty chunks and ChromaDB returns cited rules."""
    sample_text = ("Refunds are allowed within 14 days. " * 20).strip()
    chunks = chunk_text(sample_text, chunk_size=120, chunk_overlap=25)
    assert len(chunks) >= 3

    store = PolicyRAGStore(in_memory=True)
    indexed = store.index_policies()
    assert indexed >= 3

    matches = store.search(
        query="What is the automatic approval limit for refunds?", top_k=2
    )
    assert len(matches) == 2
    assert any(m["source"] == "refund_policy.md" for m in matches)