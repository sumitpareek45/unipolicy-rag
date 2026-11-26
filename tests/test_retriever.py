"""Tests for the retriever module.

These tests verify that:
- Retrieval returns LangChain Document objects
- The top_k parameter limits the number of results
- Retrieved documents include metadata

A lightweight MockEmbeddings class is used so the tests run quickly
without network calls or GPU resources.
"""

import sys
import os
import pytest

from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Path setup: allow imports from the project's src/ directory
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unipolicy.vector_store import create_vector_store
from unipolicy.retriever import retrieve


# ---------------------------------------------------------------------------
# Mock embedding model
# ---------------------------------------------------------------------------


class MockEmbeddings:
    """Deterministic embeddings for testing (returns fixed 768-dim vectors)."""

    def embed_documents(self, texts):
        return [[0.1] * 768 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 768


# ---------------------------------------------------------------------------
# Helper: build a populated vector store
# ---------------------------------------------------------------------------


def _build_store(chunks, tmp_path):
    """Create a Chroma store and add the given chunks."""
    store = create_vector_store(
        embedding_function=MockEmbeddings(),
        persist_directory=str(tmp_path / "chroma_retriever"),
    )
    store.add_documents(chunks)
    return store


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRetriever:
    """Tests for the retrieve function."""

    def test_retrieve_returns_documents(self, sample_chunks, tmp_path):
        """Query results should be LangChain Document objects."""
        store = _build_store(sample_chunks, tmp_path)

        results = retrieve(store, query="travel expense", top_k=3)

        assert len(results) > 0
        for doc in results:
            assert isinstance(doc, Document)

    def test_retrieve_respects_top_k(self, sample_chunks, tmp_path):
        """Requesting top_k=2 should return at most 2 documents."""
        store = _build_store(sample_chunks, tmp_path)

        results = retrieve(store, query="university policy", top_k=2)

        assert len(results) == 2

    def test_retrieve_returns_metadata(self, sample_chunks, tmp_path):
        """Retrieved documents should carry metadata (doc_id, title, etc.)."""
        store = _build_store(sample_chunks, tmp_path)

        results = retrieve(store, query="help desk", top_k=2)

        for doc in results:
            assert "doc_id" in doc.metadata
            assert "title" in doc.metadata
