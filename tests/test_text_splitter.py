"""Tests for the text_splitter module.

These tests verify that:
- Original metadata is preserved on every chunk
- A chunk_index field is added to chunk metadata
- Splitting produces at least as many chunks as input documents
- Chunk sizes respect the configured maximum
- An empty input list returns an empty output list
"""

import sys
import os
import pytest

from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Path setup: allow imports from the project's src/ directory
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unipolicy.text_splitter import split_documents


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSplitDocuments:
    """Tests for the split_documents function."""

    def test_split_preserves_metadata(self, sample_documents):
        """Every chunk should retain doc_id, title, url, and language."""
        chunks = split_documents(sample_documents)

        for chunk in chunks:
            assert "doc_id" in chunk.metadata
            assert "title" in chunk.metadata
            assert "url" in chunk.metadata
            assert "language" in chunk.metadata

    def test_split_adds_chunk_index(self, sample_documents):
        """Every chunk should have a 'chunk_index' in its metadata."""
        chunks = split_documents(sample_documents)

        for chunk in chunks:
            assert "chunk_index" in chunk.metadata
            assert isinstance(chunk.metadata["chunk_index"], int)

    def test_split_creates_chunks(self, sample_documents):
        """Output chunk count should be >= input document count."""
        chunks = split_documents(sample_documents)
        assert len(chunks) >= len(sample_documents)

    def test_split_respects_chunk_size(self):
        """Chunks from a long document must not exceed the requested size."""
        # Create a document with very long content (~3000 chars)
        long_content = "This is a sentence about university policy. " * 75  # ~3375 chars
        long_doc = Document(
            page_content=long_content,
            metadata={
                "doc_id": "long-001",
                "title": "Long Document",
                "url": "https://example.com",
                "language": "en",
            },
        )

        chunks = split_documents([long_doc], chunk_size=500)

        for chunk in chunks:
            assert len(chunk.page_content) <= 500, (
                f"Chunk is {len(chunk.page_content)} chars, expected <= 500"
            )

    def test_split_empty_list(self):
        """Splitting an empty list should return an empty list."""
        chunks = split_documents([])
        assert chunks == []
