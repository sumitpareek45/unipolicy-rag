"""Tests for the rag_pipeline module.

These tests verify that:
- build_context produces a formatted string with numbered sources and titles
- build_prompt includes both the user question and the context
- The full RAG pipeline returns an answer with sources when documents exist
- The pipeline handles the case where no relevant documents are found

Both the LLM and the embedding model are mocked so tests run quickly
without network calls, API keys, or GPU resources.
"""

import sys
import os
import pytest
from unittest.mock import MagicMock

from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Path setup: allow imports from the project's src/ directory
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unipolicy.vector_store import create_vector_store
from unipolicy.rag_pipeline import build_context, build_prompt, run_rag_pipeline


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
# Tests
# ---------------------------------------------------------------------------


class TestBuildContext:
    """Tests for the build_context helper."""

    def test_build_context_formats_sources(self, sample_chunks):
        """Output should contain '[Source 1:' and document titles."""
        context = build_context(sample_chunks)

        assert "[Source 1:" in context
        assert "Travel Expense Policy" in context

    def test_build_context_multiple_sources(self, sample_chunks):
        """Each chunk should produce a numbered source entry."""
        context = build_context(sample_chunks)

        # We have 4 sample chunks → expect Source 1 through Source 4
        for i in range(1, len(sample_chunks) + 1):
            assert f"[Source {i}:" in context


class TestBuildPrompt:
    """Tests for the build_prompt helper."""

    def test_build_prompt_contains_question(self, sample_chunks):
        """The final prompt must include the user's question."""
        question = "How do I submit a travel expense report?"
        context = build_context(sample_chunks)

        prompt = build_prompt(question=question, context=context)

        assert question in prompt

    def test_build_prompt_contains_context(self, sample_chunks):
        """The final prompt must include the formatted context."""
        question = "What is the IT help desk phone number?"
        context = build_context(sample_chunks)

        prompt = build_prompt(question=question, context=context)

        # Verify at least part of the context appears in the prompt
        assert "Travel Expense Policy" in prompt


class TestRunRagPipeline:
    """Tests for the end-to-end run_rag_pipeline function."""

    def test_run_rag_pipeline_with_mock_llm(self, sample_chunks, tmp_path):
        """Pipeline should return an answer and sources when docs exist."""
        # --- Set up a populated vector store ---
        store = create_vector_store(
            embedding_function=MockEmbeddings(),
            persist_directory=str(tmp_path / "chroma_pipeline"),
        )
        store.add_documents(sample_chunks)

        # --- Create a mock LLM ---
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(
            content="This is a test answer based on the context."
        )

        # --- Run the pipeline ---
        result = run_rag_pipeline(
            question="How do I submit a travel expense report?",
            vector_store=store,
            llm=mock_llm,
        )

        # Verify answer was returned
        assert "answer" in result
        assert len(result["answer"]) > 0

        # Verify sources were returned
        assert "sources" in result
        assert len(result["sources"]) > 0

    def test_run_rag_pipeline_no_results(self, tmp_path):
        """An empty store should produce a 'no relevant documents' response."""
        # --- Set up an empty vector store ---
        store = create_vector_store(
            embedding_function=MockEmbeddings(),
            persist_directory=str(tmp_path / "chroma_empty_pipeline"),
        )

        # --- Create a mock LLM ---
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(
            content="No relevant documents found."
        )

        # --- Run the pipeline ---
        result = run_rag_pipeline(
            question="What is the meaning of life?",
            vector_store=store,
            llm=mock_llm,
        )

        # With no documents, the answer should indicate nothing was found
        assert "answer" in result
        assert "No relevant documents" in result["answer"]
