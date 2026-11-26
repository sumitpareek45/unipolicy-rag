"""Tests for the vector_store module.

These tests verify that:
- A freshly-created Chroma collection reports a count of 0
- Adding document chunks increases the collection count correctly
- Error classification correctly separates retryable from permanent errors
- Delay parsing correctly extracts wait times from Gemini API error responses
- Ingestion skipping avoids re-embedding already indexed chunks
- Rebuild safely clears and recreates collections

A lightweight MockEmbeddings class is used instead of a real embedding
model so the tests run quickly without network calls or GPU.
"""

import sys
import os
import pytest
import tempfile

from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Path setup: allow imports from the project's src/ directory
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unipolicy.vector_store import (
    create_vector_store,
    get_vector_store,
    get_collection_count,
    add_documents,
    rebuild_collection,
    _is_retryable_error,
    _parse_retry_delay,
    DailyQuotaExceededError,
    PermanentAPIError,
)


# ---------------------------------------------------------------------------
# Mock embedding model
# ---------------------------------------------------------------------------


class MockEmbeddings:
    """Deterministic embeddings for testing (returns fixed 768-dim vectors)."""

    def embed_documents(self, texts):
        """Return a list of constant vectors, one per input text."""
        return [[0.1] * 768 for _ in texts]

    def embed_query(self, text):
        """Return a single constant vector for a query string."""
        return [0.1] * 768


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestVectorStore:
    """Tests for vector store creation, counting, and resilient batching."""

    def test_get_collection_count_empty(self, tmp_path):
        """A brand-new vector store should contain 0 documents."""
        store = create_vector_store(
            embedding_function=MockEmbeddings(),
            persist_directory=str(tmp_path / "chroma_empty"),
        )
        count = get_collection_count(store)
        assert count == 0

    def test_add_and_count_documents(self, sample_chunks, tmp_path):
        """After adding chunks, the count should match the number added."""
        store = create_vector_store(
            embedding_function=MockEmbeddings(),
            persist_directory=str(tmp_path / "chroma_with_docs"),
        )

        store.add_documents(sample_chunks)
        count = get_collection_count(store)
        assert count == len(sample_chunks)

    def test_is_retryable_error(self):
        """Verify error classification logic."""
        # Rate limit / Resource exhausted
        retryable, daily = _is_retryable_error(Exception("429 RESOURCE_EXHAUSTED"))
        assert retryable is True
        assert daily is False

        # Daily quota exceeded
        retryable, daily = _is_retryable_error(Exception("429 RESOURCE_EXHAUSTED: RequestsPerDay exceeded"))
        assert retryable is True
        assert daily is True

        # Transient server error
        retryable, daily = _is_retryable_error(Exception("503 Service Unavailable"))
        assert retryable is True
        assert daily is False

        # Permanent client error (400)
        retryable, daily = _is_retryable_error(Exception("400 INVALID_ARGUMENT: Batch size exceeds 100"))
        assert retryable is False
        assert daily is False

        # Permanent auth error (401)
        retryable, daily = _is_retryable_error(Exception("401 UNAUTHENTICATED: Invalid API key"))
        assert retryable is False
        assert daily is False

        # Permanent model not found (404)
        retryable, daily = _is_retryable_error(Exception("404 NOT_FOUND: Model not found"))
        assert retryable is False
        assert daily is False

    def test_parse_retry_delay(self):
        """Verify regex extraction of retry delays."""
        # Format 1: "Please retry in 8.812733598s."
        delay1 = _parse_retry_delay("Please retry in 8.5s.", attempt=1)
        assert delay1 == 10.5  # 8.5 + 2.0 buffer

        # Format 2: "retryDelay: '44s'"
        delay2 = _parse_retry_delay("Some text with retryDelay: '44s' inside", attempt=1)
        assert delay2 == 46.0  # 44 + 2.0 buffer

        # Format 3: fallback to exponential backoff
        delay3 = _parse_retry_delay("General rate limit with no time", attempt=2, initial_backoff=5.0)
        assert delay3 == 10.0  # 5.0 * 2^1

    def test_add_documents_batching_and_stats(self, sample_chunks, tmp_path):
        """Test add_documents helper function with stats and skipping."""
        store = create_vector_store(
            embedding_function=MockEmbeddings(),
            persist_directory=str(tmp_path / "chroma_batch_test"),
            collection_name="batch_test",
        )

        stats = add_documents(
            vector_store=store,
            chunks=sample_chunks,
            batch_size=2,
            delay_between_batches=0.0,
            skip_existing=True,
        )

        assert stats["status"] == "completed"
        assert stats["total_input_chunks"] == len(sample_chunks)
        assert stats["newly_indexed_chunks"] == len(sample_chunks)
        assert stats["already_indexed_chunks"] == 0
        assert stats["total_collection_chunks"] == len(sample_chunks)

        # Ingesting again with skip_existing=True should skip all chunks
        stats_repeat = add_documents(
            vector_store=store,
            chunks=sample_chunks,
            batch_size=2,
            delay_between_batches=0.0,
            skip_existing=True,
        )

        assert stats_repeat["already_indexed_chunks"] == len(sample_chunks)
        assert stats_repeat["newly_indexed_chunks"] == 0
        assert stats_repeat["total_collection_chunks"] == len(sample_chunks)

    def test_rebuild_collection(self, sample_chunks, tmp_path):
        """Test clean rebuild functionality."""
        dir_path = str(tmp_path / "chroma_rebuild_test")
        emb = MockEmbeddings()

        # Step 1: Initial creation with 2 chunks
        store1 = create_vector_store(
            embedding_function=emb,
            persist_directory=dir_path,
            collection_name="rebuild_test",
        )
        add_documents(store1, sample_chunks[:2], delay_between_batches=0.0)
        assert get_collection_count(store1) == 2

        # Step 2: Rebuild with all chunks
        store2, stats = rebuild_collection(
            persist_directory=dir_path,
            collection_name="rebuild_test",
            embeddings=emb,
            chunks=sample_chunks,
            batch_size=2,
            delay_between_batches=0.0,
        )

        assert get_collection_count(store2) == len(sample_chunks)
        assert stats["newly_indexed_chunks"] == len(sample_chunks)
        assert stats["total_collection_chunks"] == len(sample_chunks)
