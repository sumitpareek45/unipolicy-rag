"""
Tests for local Sentence Transformers embeddings and ChromaDB integration.

Verifies:
1. Local embedding generation using sentence-transformers/all-MiniLM-L6-v2.
2. Embedding vector dimensionality is strictly 384.
3. Document and query embeddings use the exact same model and consistent normalization.
4. Model caching reuses loaded weights across instances.
5. ChromaDB integration for indexing and retrieval using 384-dimensional vectors.
6. Resumable ingestion and deduplication.
7. Confirmation that Google Gemini embedding API is NEVER invoked.
8. End-to-end RAG pipeline compatibility with local embeddings and Gemini LLM.
"""

import math
import os
import sys
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

# Path setup: allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unipolicy import config
from unipolicy.embeddings import (
    DEFAULT_LOCAL_MODEL,
    EMBEDDING_DIMENSION,
    LocalHuggingFaceEmbeddings,
    get_sentence_transformer,
)
from unipolicy.vector_store import (
    get_embeddings,
    get_vector_store,
    get_collection_count,
    add_documents,
    ingest_dataset_streaming,
    rebuild_collection,
)
from unipolicy.document_loader import iter_document_batches
from unipolicy.rag_pipeline import run_rag_pipeline


@pytest.fixture(scope="module")
def local_embeddings():
    """Provide a cached LocalHuggingFaceEmbeddings instance."""
    return LocalHuggingFaceEmbeddings(model_name=DEFAULT_LOCAL_MODEL)


class TestLocalEmbeddings:
    """Test suite for Sentence Transformers local embeddings."""

    def test_local_embedding_generation(self, local_embeddings):
        """Verify that embeddings are generated for document lists."""
        texts = [
            "University of Kassel administrative guidelines.",
            "Erasmus staff training and mobility procedures.",
        ]
        vectors = local_embeddings.embed_documents(texts)
        assert len(vectors) == 2
        assert all(isinstance(v, list) for v in vectors)
        assert all(len(v) == 384 for v in vectors)

    def test_embedding_dimension_is_384(self, local_embeddings):
        """Verify strictly 384-dimensional output for both documents and queries."""
        doc_vecs = local_embeddings.embed_documents(["Sample policy text."])
        query_vec = local_embeddings.embed_query("Sample search query.")

        assert len(doc_vecs[0]) == EMBEDDING_DIMENSION
        assert len(query_vec) == EMBEDDING_DIMENSION
        assert EMBEDDING_DIMENSION == 384

    def test_document_and_query_same_model_and_normalization(self, local_embeddings):
        """Verify that documents and queries use the same model and consistent L2 normalization."""
        text = "Staff travel expense guidelines."
        doc_vec = local_embeddings.embed_documents([text])[0]
        query_vec = local_embeddings.embed_query(text)

        # Because normalize_embeddings=True, L2 norm should equal 1.0 (within float tolerance)
        doc_norm = math.sqrt(sum(x * x for x in doc_vec))
        query_norm = math.sqrt(sum(x * x for x in query_vec))
        assert math.isclose(doc_norm, 1.0, abs_tol=1e-4)
        assert math.isclose(query_norm, 1.0, abs_tol=1e-4)

        # Same text embedded as doc and query should produce identical vectors
        for d_val, q_val in zip(doc_vec, query_vec):
            assert math.isclose(d_val, q_val, abs_tol=1e-5)

    def test_model_caching_singleton(self):
        """Verify that multiple instances share the same underlying model in memory."""
        emb1 = LocalHuggingFaceEmbeddings(model_name=DEFAULT_LOCAL_MODEL)
        emb2 = LocalHuggingFaceEmbeddings(model_name=DEFAULT_LOCAL_MODEL)

        assert emb1._model is emb2._model

    def test_chromadb_indexing_and_retrieval_local(self, local_embeddings, tmp_path):
        """Verify ChromaDB stores and retrieves documents with local embeddings."""
        test_dir = str(tmp_path / "chroma_test_local")
        coll_name = "unipolicy_minilm_test"

        vector_store = get_vector_store(
            persist_directory=test_dir,
            collection_name=coll_name,
            embeddings=local_embeddings,
        )

        sample_chunks = [
            Document(
                page_content="Business trips must be recorded and submitted via SAP Employee Self Service (ESS).",
                metadata={"doc_id": "doc-travel", "chunk_index": 0, "title": "SAP Travel Policy", "url": "https://example.com/travel"},
            ),
            Document(
                page_content="Erasmus staff mobility requires a Mobility Agreement and Grant Agreement before departure.",
                metadata={"doc_id": "doc-erasmus", "chunk_index": 0, "title": "Erasmus Mobility", "url": "https://example.com/erasmus"},
            ),
        ]

        add_documents(vector_store, sample_chunks, skip_existing=False)
        assert get_collection_count(vector_store) == 2

        # Query for travel
        results = vector_store.similarity_search("How do I submit travel expense reports?", k=1)
        assert len(results) == 1
        assert results[0].metadata["doc_id"] == "doc-travel"
        assert "SAP Employee Self Service" in results[0].page_content

    def test_resumable_ingestion_local(self, local_embeddings, tmp_path):
        """Verify that resumable ingestion skips previously indexed chunks without duplicates."""
        test_dir = str(tmp_path / "chroma_test_resume")
        coll_name = "unipolicy_minilm_resume"

        vector_store = get_vector_store(
            persist_directory=test_dir,
            collection_name=coll_name,
            embeddings=local_embeddings,
        )

        chunk1 = Document(page_content="Content 1", metadata={"doc_id": "doc1", "chunk_index": 0})
        chunk2 = Document(page_content="Content 2", metadata={"doc_id": "doc2", "chunk_index": 0})

        # Add chunk 1
        stats1 = add_documents(vector_store, [chunk1], skip_existing=True)
        assert stats1["newly_indexed_chunks"] == 1
        assert stats1["already_indexed_chunks"] == 0
        assert get_collection_count(vector_store) == 1

        # Ingest both chunk 1 and chunk 2 with skip_existing=True
        stats2 = add_documents(vector_store, [chunk1, chunk2], skip_existing=True)
        assert stats2["already_indexed_chunks"] == 1
        assert stats2["newly_indexed_chunks"] == 1
        assert get_collection_count(vector_store) == 2

    def test_no_gemini_embedding_calls(self, local_embeddings, tmp_path):
        """Verify that Google Gemini embedding API is NEVER invoked during local embedding or indexing."""
        with patch("langchain_google_genai.GoogleGenerativeAIEmbeddings") as mock_gemini_emb:
            # Initialize default embeddings from factory
            emb = get_embeddings()
            assert isinstance(emb, LocalHuggingFaceEmbeddings)

            # Generate vectors
            vecs = emb.embed_documents(["Test doc without Gemini."])
            assert len(vecs[0]) == 384

            q_vec = emb.embed_query("Test query without Gemini.")
            assert len(q_vec) == 384

            # Verify Gemini embedding was never called
            mock_gemini_emb.assert_not_called()

    def test_streaming_ingestion_batches_avoid_full_memory_load(self, sample_dataset_path, local_embeddings, tmp_path):
        """Verify that streaming document iterator yields documents in controlled batches."""
        batches = list(iter_document_batches(sample_dataset_path, batch_size=2))
        assert len(batches) >= 2
        for b in batches:
            assert len(b) <= 2
            assert all(isinstance(d, Document) for d in b)

    def test_rag_pipeline_with_local_embeddings_and_gemini_llm(self, local_embeddings, tmp_path):
        """Verify end-to-end RAG pipeline using local embeddings for retrieval and LLM for generation."""
        test_dir = str(tmp_path / "chroma_test_rag")
        vector_store = get_vector_store(
            persist_directory=test_dir,
            collection_name="unipolicy_minilm_rag",
            embeddings=local_embeddings,
        )

        doc = Document(
            page_content="Business travel expenses must be submitted within 30 days via the SAP ESS system.",
            metadata={"doc_id": "policy-001", "title": "Travel Policy", "url": "https://example.com/policy"},
        )
        add_documents(vector_store, [doc], skip_existing=False)

        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Employees submit travel reports within 30 days via SAP ESS."
        mock_llm.invoke.return_value = mock_response

        result = run_rag_pipeline(
            vector_store=vector_store,
            llm=mock_llm,
            question="How do employees submit travel reports?",
            top_k=1,
        )

        assert "SAP ESS" in result["answer"]
        assert len(result["sources"]) == 1
        assert result["sources"][0]["title"] == "Travel Policy"
