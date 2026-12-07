"""Local RAG pipeline: Markdown ingestion, overlapping chunking, and ChromaDB retrieval."""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import chromadb

# Allow running directly via `python src/rag.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHROMA_DIR, POLICIES_DIR

COLLECTION_NAME = "company_policies"


def chunk_text(
    text: str, chunk_size: int = 350, chunk_overlap: int = 60
) -> List[str]:
    """Split text into overlapping chunks while respecting paragraph boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # If a single paragraph is longer than chunk_size, slice with overlap
            if len(para) > chunk_size:
                step = max(1, chunk_size - chunk_overlap)
                for start in range(0, len(para), step):
                    piece = para[start : start + chunk_size].strip()
                    if piece:
                        chunks.append(piece)
                current = ""
            else:
                # Keep tail overlap from previous chunk for context continuity
                overlap_prefix = (
                    chunks[-1][-chunk_overlap:].strip()
                    if chunks and chunk_overlap > 0
                    else ""
                )
                current = (
                    f"{overlap_prefix}\n{para}".strip() if overlap_prefix else para
                )

    if current:
        chunks.append(current)

    return chunks


class PolicyRAGStore:
    """Manages indexing policy Markdown files and semantic retrieval via ChromaDB."""

    def __init__(
        self,
        policies_dir: Optional[Path] = None,
        chroma_dir: Optional[Path] = None,
        in_memory: bool = False,
    ) -> None:
        self.policies_dir = policies_dir or POLICIES_DIR
        self.chroma_dir = chroma_dir or CHROMA_DIR

        if in_memory:
            self.client = chromadb.EphemeralClient()
        else:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.chroma_dir))

        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

    def index_policies(self) -> int:
        """Read all .md files in policies_dir, chunk them, and upsert into ChromaDB."""
        md_files = sorted(self.policies_dir.glob("*.md"))
        if not md_files:
            raise FileNotFoundError(
                f"No .md policy files found in {self.policies_dir}"
            )

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for md_file in md_files:
            raw_text = md_file.read_text(encoding="utf-8")
            chunks = chunk_text(raw_text)
            for idx, chunk in enumerate(chunks):
                chunk_id = f"{md_file.name}::chunk_{idx}"
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(
                    {
                        "source": md_file.name,
                        "chunk_index": idx,
                    }
                )

        # upsert() safely updates existing IDs so re-running never creates duplicates
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(ids)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top_k relevant policy chunks along with their source filenames."""
        if self.collection.count() == 0:
            self.index_policies()

        total = self.collection.count()
        n_results = min(max(1, top_k), total)

        raw = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]
        ids = raw.get("ids", [[]])[0]

        results: List[Dict[str, Any]] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            results.append(
                {
                    "chunk_id": chunk_id,
                    "source": meta.get("source", "unknown"),
                    "text": doc,
                    "distance": round(float(dist), 4),
                }
            )
        return results


# Lazy singleton so the app opens ChromaDB only once
_default_rag_store: Optional[PolicyRAGStore] = None


def get_rag_store() -> PolicyRAGStore:
    """Return the shared PolicyRAGStore instance."""
    global _default_rag_store
    if _default_rag_store is None:
        _default_rag_store = PolicyRAGStore()
    return _default_rag_store


def search_policies(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Convenience helper used by tools and tests to query company policies."""
    return get_rag_store().search(query=query, top_k=top_k)


if __name__ == "__main__":
    store = get_rag_store()
    total_chunks = store.index_policies()
    print(f"Indexed {total_chunks} policy chunks into {CHROMA_DIR}")