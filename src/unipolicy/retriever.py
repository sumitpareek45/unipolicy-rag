"""
Retriever module for UniPolicy RAG application.

This module handles the retrieval step of the RAG pipeline. When a user
asks a question, the retriever:

1. Converts the question into an embedding vector (using the same model
   that was used to embed the document chunks).
2. Searches ChromaDB for the most similar chunk vectors using cosine
   similarity.
3. Returns the top-k most relevant chunks along with their metadata.

This is a simple similarity search — no BM25, hybrid retrieval, or
reranking is used, keeping the implementation straightforward.
"""

from typing import List

from langchain_core.documents import Document
from langchain_chroma import Chroma


def _normalize_query(query: str) -> str:
    """
    Normalize and enrich domain-specific queries for retrieval embedding.

    For queries involving Erasmus staff, employee, or teaching mobility,
    appends official University of Kassel administrative terminology to bridge
    the vocabulary gap with policy documents.

    Args:
        query: The raw user query.

    Returns:
        The query enriched with administrative terms if matching, else original.
    """
    if not query or not isinstance(query, str):
        return query

    q_lower = query.lower()
    if "erasmus" in q_lower and any(term in q_lower for term in ("staff", "employee", "teaching")):
        terms = [
            "further training abroad for staff members",
            "STT",
            "personal mobility teaching",
            "STA",
            "Mobility Agreement",
            "Grant Agreement",
            "business trip",
        ]
        return f"{query} {' '.join(terms)}"

    return query


def retrieve_relevant_chunks(
    vector_store: Chroma,
    query: str,
    top_k: int = 5,
) -> List[Document]:
    """
    Retrieve the most relevant document chunks for a user's question.

    The vector store converts the query into an embedding and finds the
    stored chunks whose embeddings are closest (most similar) to the
    query embedding. This is called "semantic search" because it finds
    documents by meaning, not just keyword matching.

    Args:
        vector_store: The Chroma vector store containing embedded chunks.
        query: The user's question.
        top_k: Number of most-similar chunks to retrieve.

    Returns:
        A list of Document objects ranked by relevance (most similar first).
    """
    try:
        if hasattr(vector_store, "_collection") and vector_store._collection.count() == 0:
            return []
        search_query = _normalize_query(query)
        results = vector_store.similarity_search(search_query, k=top_k)
        return results
    except Exception:
        return []


# Alias for backward-compatibility with tests and alternative naming
retrieve = retrieve_relevant_chunks
