"""EvidenceOps RAG Retrieval Module.

Syllabus Concept:
    Unit III - Retrieval-Augmented Generation (RAG) with FAISS.
    Demonstrates vector indexing, dense semantic retrieval with local embeddings
    (sentence-transformers all-MiniLM-L6-v2), and similarity score computation
    to ground LLM reasoning in verified runbooks.
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.tools import tool

# Guardrail similarity threshold:
# FAISS IndexFlatL2 measures L2 Euclidean distance (lower is closer/better).
# In normalized Euclidean space, distance < 1.05 corresponds to strong semantic alignment.
# We also compute a normalized confidence score: max(0.0, 1.0 - (distance / 1.5))
SIMILARITY_THRESHOLD = 1.05

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNBOOKS_DIR = DATA_DIR / "runbooks"
INDEX_PATH = DATA_DIR / "faiss_index"

_EMBEDDINGS: Optional[HuggingFaceEmbeddings] = None
_VECTOR_STORE: Optional[FAISS] = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Initialize or reuse local HuggingFace embeddings model (no external API calls)."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _EMBEDDINGS


def build_index() -> FAISS:
    """Read data/runbooks, index markdown documents with metadata, and persist FAISS index to disk.

    Returns:
        FAISS: Persisted vector store index.
    """
    if not RUNBOOKS_DIR.exists():
        raise FileNotFoundError(f"Runbooks directory not found at {RUNBOOKS_DIR}")

    documents: List[Document] = []
    runbook_files = sorted(list(RUNBOOKS_DIR.glob("RB-*.md")))

    for file_path in runbook_files:
        content = file_path.read_text(encoding="utf-8")
        runbook_id_match = re.search(r"\[(RB-\d{3})\]", content)
        runbook_id = runbook_id_match.group(1) if runbook_id_match else file_path.stem

        title_match = re.search(r"##\s*Title\s*\n+([^\n]+)", content)
        title = title_match.group(1).strip() if title_match else file_path.stem

        doc = Document(
            page_content=content,
            metadata={
                "id": runbook_id,
                "title": title,
                "source": file_path.name,
            },
        )
        documents.append(doc)

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)
    INDEX_PATH.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(INDEX_PATH))
    return vectorstore


def load_index() -> FAISS:
    """Load the FAISS index from disk or automatically build it if missing."""
    global _VECTOR_STORE
    if _VECTOR_STORE is not None:
        return _VECTOR_STORE

    embeddings = get_embeddings()
    if (INDEX_PATH / "index.faiss").exists():
        _VECTOR_STORE = FAISS.load_local(
            str(INDEX_PATH),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    else:
        _VECTOR_STORE = build_index()
    return _VECTOR_STORE


def search_runbooks(query: str, k: int = 3) -> List[Dict[str, Any]]:
    """Search vector store for runbooks matching query and return results with distance scores.

    Args:
        query (str): Problem query or extracted error facts.
        k (int): Number of top documents to retrieve.

    Returns:
        List[Dict[str, Any]]: Retrieved runbooks with id, title, content, distance, and similarity_score.
    """
    vectorstore = load_index()
    results_with_scores = vectorstore.similarity_search_with_score(query, k=k)

    retrieved = []
    for doc, distance in results_with_scores:
        # Distance is L2 Euclidean distance.
        # When embeddings are normalized: distance in [0, 2].
        # Normalized similarity confidence score: 1.0 - (distance / 2.0)
        norm_score = max(0.0, min(1.0, 1.0 - (float(distance) / 1.5)))
        retrieved.append({
            "id": doc.metadata.get("id", "UNKNOWN"),
            "title": doc.metadata.get("title", "Unknown Runbook"),
            "content": doc.page_content,
            "distance": float(distance),
            "similarity_score": round(norm_score, 3),
        })
    return retrieved


@tool("search_runbooks")
def search_runbooks_tool(query: str) -> List[Dict[str, Any]]:
    """Search incident remediation runbooks using semantic vector search. Returns matching runbook entries and scores."""
    return search_runbooks(query, k=3)


if __name__ == "__main__":
    print("Building FAISS index for runbooks...")
    idx = build_index()
    print(f"FAISS index successfully built and saved to {INDEX_PATH}")
    test_results = search_runbooks("Database QueuePool timeout connection limit reached", k=2)
    print("\nTest Search Result:")
    for r in test_results:
        print(f"ID: {r['id']} | Title: {r['title']} | Score: {r['similarity_score']} | Dist: {r['distance']:.3f}")
