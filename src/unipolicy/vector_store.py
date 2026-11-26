"""
Vector Store module for UniPolicy RAG application.

This module manages the ChromaDB vector database and text embeddings.

Supports both:
1. Local embeddings via sentence-transformers (all-MiniLM-L6-v2, 384 dimensions) - Default.
   Completely local, free, zero API rate limits, fast CPU/MPS inference.
2. Google Gemini embeddings (models/gemini-embedding-001) - Optional legacy provider.

ChromaDB is configured for persistent storage so the embeddings survive
between application restarts. Collections are kept strictly separated:
- 'unipolicy_minilm': Local sentence-transformers embeddings (384 dimensions).
- 'unipolicy_documents': Legacy Google Gemini embeddings (3072 dimensions).
"""

import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

from unipolicy import config
from unipolicy.embeddings import LocalHuggingFaceEmbeddings, DEFAULT_LOCAL_MODEL


class DailyQuotaExceededError(Exception):
    """Raised when the Gemini API daily quota limit is reached."""
    pass


class PermanentAPIError(Exception):
    """Raised when an unrecoverable API error occurs (400, 401, 403, 404)."""
    pass


def _is_retryable_error(error: Exception) -> Tuple[bool, bool]:
    """
    Classify whether an exception is retryable and whether it indicates daily quota exhaustion.
    Preserved for backward compatibility.
    """
    err_msg = str(error)
    err_lower = err_msg.lower()

    permanent_indicators = [
        "400", "invalid_argument", "invalid argument",
        "401", "unauthenticated", "invalid api key",
        "403", "permission_denied", "permission denied",
        "404", "not_found", "model not found",
    ]
    for ind in permanent_indicators:
        if ind in err_lower:
            return False, False

    is_daily_quota = (
        "requestsperday" in err_lower
        or "daily limit" in err_lower
        or "daily quota" in err_lower
        or "per day" in err_lower
    )

    retryable_indicators = [
        "429", "resource_exhausted", "quota", "rate limit",
        "500", "internal server error", "502", "bad gateway",
        "503", "unavailable", "504", "gateway timeout",
        "connection reset", "connection refused", "connecterror",
        "readtimeout", "timeout", "remotedisconnected",
    ]
    for ind in retryable_indicators:
        if ind in err_lower:
            return True, is_daily_quota

    return False, False


def _parse_retry_delay(error_message: str, attempt: int, initial_backoff: float = 5.0, max_backoff: float = 120.0) -> float:
    """
    Extract suggested retry delay from API error response, or fallback to exponential backoff.
    Preserved for backward compatibility.
    """
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", error_message, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0

    match = re.search(r"retryDelay[\'\":\s]+(\d+)", error_message, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0

    exp_delay = initial_backoff * (2 ** (attempt - 1))
    return min(exp_delay, max_backoff)


def get_embeddings(
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
) -> Embeddings:
    """
    Initialize the embedding model.

    Defaults to the local SentenceTransformer embedding model (all-MiniLM-L6-v2),
    which produces 384-dimensional normalized vectors locally with no API calls.
    Also supports Google Gemini embeddings if provider is explicitly set to "gemini".

    Args:
        model_name: Name of the embedding model.
        api_key: Google Gemini API key (only needed if using Gemini provider).
        provider: "local" (default) or "gemini".

    Returns:
        A LangChain-compatible Embeddings instance.
    """
    effective_provider = provider or config.EMBEDDING_PROVIDER

    # Detect provider from model name if not explicitly specified
    if model_name:
        if "gemini" in model_name.lower() or "models/" in model_name.lower():
            effective_provider = "gemini"
        elif "sentence-transformers" in model_name.lower() or "minilm" in model_name.lower():
            effective_provider = "local"

    if effective_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        key = api_key or config.GEMINI_API_KEY
        m = model_name or config.GEMINI_EMBEDDING_MODEL
        return GoogleGenerativeAIEmbeddings(model=m, google_api_key=key)

    # Default to local sentence-transformers (all-MiniLM-L6-v2)
    m = model_name or config.EMBEDDING_MODEL
    return LocalHuggingFaceEmbeddings(
        model_name=m,
        batch_size=config.EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
    )


def get_vector_store(
    persist_directory: Optional[str] = None,
    collection_name: Optional[str] = None,
    embeddings: Optional[Embeddings] = None,
    embedding_function: Optional[Embeddings] = None,
) -> Chroma:
    """
    Initialize or load a persistent ChromaDB vector store.

    If the collection already exists in persist_directory, ChromaDB loads
    it. Otherwise, creates a new collection.

    Args:
        persist_directory: Directory for ChromaDB persistent storage.
        collection_name: Name of the collection (defaults to config.COLLECTION_NAME).
        embeddings: The embedding model to use for documents and queries.
        embedding_function: Alias for embeddings.

    Returns:
        A Chroma vector store instance.
    """
    persist_dir = persist_directory or config.CHROMA_DB_PATH
    coll_name = collection_name or config.COLLECTION_NAME
    emb = embeddings if embeddings is not None else embedding_function

    if emb is None:
        emb = get_embeddings()

    return Chroma(
        collection_name=coll_name,
        embedding_function=emb,
        persist_directory=persist_dir,
    )


# Alias for backward-compatibility with tests
create_vector_store = get_vector_store


def get_collection_count(vector_store: Chroma) -> int:
    """
    Get the number of document chunks stored in the vector store collection.

    Returns:
        The count of stored chunks, or 0 if empty/uninitialized.
    """
    try:
        return vector_store._collection.count()
    except Exception:
        return 0


def add_documents(
    vector_store: Chroma,
    chunks: List[Document],
    batch_size: Optional[int] = None,
    delay_between_batches: Optional[float] = None,
    skip_existing: bool = True,
    max_retries: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Add document chunks to the vector store with deduplication and progress reporting.

    Each chunk receives a deterministic ID: {doc_id}_chunk_{chunk_index}.
    If skip_existing is True, chunks already present in ChromaDB are skipped.

    Args:
        vector_store: Target Chroma vector store.
        chunks: List of Document chunks to embed and store.
        batch_size: Number of chunks per embedding batch.
        delay_between_batches: Optional delay between batches (seconds).
        skip_existing: If True, skip chunks already present in the collection.
        max_retries: Maximum retry attempts for transient errors.

    Returns:
        Dictionary summarizing ingestion statistics.
    """
    effective_batch_size = batch_size if batch_size is not None else config.EMBEDDING_BATCH_SIZE
    effective_delay = delay_between_batches if delay_between_batches is not None else config.EMBEDDING_DELAY
    effective_retries = max_retries if max_retries is not None else config.MAX_RETRIES

    total_chunks = len(chunks)
    if total_chunks == 0:
        return {
            "total_input_chunks": 0,
            "already_indexed_chunks": 0,
            "newly_indexed_chunks": 0,
            "total_collection_chunks": get_collection_count(vector_store),
            "total_batches": 0,
            "total_retries": 0,
            "elapsed_seconds": 0.0,
            "status": "completed",
        }

    # Generate deterministic IDs based on doc_id and chunk_index
    ids = []
    for chunk in chunks:
        doc_id = chunk.metadata.get("doc_id", "unknown")
        chunk_index = chunk.metadata.get("chunk_index", 0)
        ids.append(f"{doc_id}_chunk_{chunk_index}")

    # Check for existing IDs to allow safe resuming
    skipped_count = 0
    if skip_existing:
        try:
            existing_res = vector_store.get(include=[])
            existing_ids = set(existing_res.get("ids", []))
        except Exception:
            existing_ids = set()

        if existing_ids:
            filtered_chunks = []
            filtered_ids = []
            for chunk, chunk_id in zip(chunks, ids):
                if chunk_id not in existing_ids:
                    filtered_chunks.append(chunk)
                    filtered_ids.append(chunk_id)
            skipped_count = total_chunks - len(filtered_chunks)
            chunks = filtered_chunks
            ids = filtered_ids

    to_process = len(chunks)
    if to_process == 0:
        return {
            "total_input_chunks": total_chunks,
            "already_indexed_chunks": skipped_count,
            "newly_indexed_chunks": 0,
            "total_collection_chunks": get_collection_count(vector_store),
            "total_batches": 0,
            "total_retries": 0,
            "elapsed_seconds": 0.0,
            "status": "completed",
        }

    num_batches = math.ceil(to_process / effective_batch_size)
    start_time = time.time()
    newly_added = 0
    status = "completed"

    try:
        for i in range(0, to_process, effective_batch_size):
            batch_end = min(i + effective_batch_size, to_process)
            batch_chunks = chunks[i:batch_end]
            batch_ids = ids[i:batch_end]
            batch_num = (i // effective_batch_size) + 1

            # Store batch into Chroma (triggers local embedding generation)
            vector_store.add_documents(batch_chunks, ids=batch_ids)
            newly_added += len(batch_chunks)

            # Progress calculation
            pct = (newly_added / to_process) * 100
            elapsed = time.time() - start_time
            rate = newly_added / elapsed if elapsed > 0 else 0
            remaining = to_process - newly_added
            eta_sec = remaining / rate if rate > 0 else 0
            eta_str = f"{int(eta_sec // 60)}m {int(eta_sec % 60):02d}s"

            print(
                f"  📦 Batch {batch_num}/{num_batches}: "
                f"{newly_added}/{to_process} chunks ({pct:.1f}%) | "
                f"Elapsed: {elapsed:.1f}s | ETA: {eta_str}"
            )

            if batch_end < to_process and effective_delay > 0:
                time.sleep(effective_delay)

    except KeyboardInterrupt:
        print("\n\n⚠️  Ingestion paused by user (Ctrl+C).")
        print("   All processed batches are safely stored in ChromaDB.")
        print("   Resume anytime with: PYTHONPATH=src python -m unipolicy ingest\n")
        status = "interrupted_by_user"

    elapsed_total = time.time() - start_time
    final_count = get_collection_count(vector_store)

    return {
        "total_input_chunks": total_chunks,
        "already_indexed_chunks": skipped_count,
        "newly_indexed_chunks": newly_added,
        "total_collection_chunks": final_count,
        "total_batches": num_batches,
        "total_retries": 0,
        "elapsed_seconds": round(elapsed_total, 2),
        "status": status,
    }


def ingest_dataset_streaming(
    vector_store: Chroma,
    dataset_path: str = config.DATASET_PATH,
    doc_batch_size: int = config.DOCUMENT_BATCH_SIZE,
    max_documents: int = config.MAX_DOCUMENTS,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    embedding_batch_size: int = config.EMBEDDING_BATCH_SIZE,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """
    Ingest the dataset incrementally in streaming document batches.

    Guarantees that all 24,171 records / 99,369 chunks are NOT loaded into RAM
    simultaneously. Documents are read in batches of doc_batch_size, chunked,
    embedded with the local model, and persisted immediately.

    Args:
        vector_store: Target Chroma vector store.
        dataset_path: Path to documents.jsonl.gz.
        doc_batch_size: Number of documents to read and process per cycle.
        max_documents: Maximum total documents to load (0 = all).
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Character overlap between consecutive chunks.
        embedding_batch_size: Sub-batch size for sentence-transformers encode.
        skip_existing: If True, skips chunks already present in ChromaDB.

    Returns:
        Ingestion summary dictionary.
    """
    from unipolicy.document_loader import iter_document_batches
    from unipolicy.text_splitter import split_documents

    # Retrieve existing chunk IDs to avoid duplicate processing
    existing_ids: Set[str] = set()
    if skip_existing:
        try:
            res = vector_store.get(include=[])
            existing_ids = set(res.get("ids", []))
            if existing_ids:
                print(f"ℹ️  Found {len(existing_ids):,} chunks already stored in collection '{vector_store._collection.name}'.")
        except Exception:
            existing_ids = set()

    start_time = time.time()
    total_docs_processed = 0
    total_chunks_generated = 0
    total_chunks_skipped = 0
    total_chunks_added = 0
    batch_idx = 0
    status = "completed"

    print(f"\n🚀 Starting streaming ingestion from: {dataset_path}")
    print(f"   Document batch size: {doc_batch_size} | Embedding batch size: {embedding_batch_size}")
    print(f"   Collection: {vector_store._collection.name} (Local MiniLM-L6-v2)\n")

    try:
        for doc_batch in iter_document_batches(dataset_path, batch_size=doc_batch_size, max_documents=max_documents):
            batch_idx += 1
            docs_in_batch = len(doc_batch)
            total_docs_processed += docs_in_batch

            # Split only this batch of documents
            chunks = split_documents(doc_batch, chunk_size, chunk_overlap)
            total_chunks_generated += len(chunks)

            # Generate deterministic IDs
            chunk_ids = [
                f"{c.metadata.get('doc_id', 'unknown')}_chunk_{c.metadata.get('chunk_index', 0)}"
                for c in chunks
            ]

            # Filter out chunks that are already indexed
            if skip_existing and existing_ids:
                to_add_chunks = []
                to_add_ids = []
                for c, cid in zip(chunks, chunk_ids):
                    if cid in existing_ids:
                        total_chunks_skipped += 1
                    else:
                        to_add_chunks.append(c)
                        to_add_ids.append(cid)
            else:
                to_add_chunks = chunks
                to_add_ids = chunk_ids

            if to_add_chunks:
                # Add to vector store in sub-batches
                for sub_i in range(0, len(to_add_chunks), embedding_batch_size):
                    sub_chunks = to_add_chunks[sub_i : sub_i + embedding_batch_size]
                    sub_ids = to_add_ids[sub_i : sub_i + embedding_batch_size]
                    vector_store.add_documents(sub_chunks, ids=sub_ids)
                    existing_ids.update(sub_ids)
                    total_chunks_added += len(sub_chunks)

            elapsed = time.time() - start_time
            rate = total_chunks_added / elapsed if elapsed > 0 else 0
            print(
                f"  📄 Doc Cycle {batch_idx}: processed {total_docs_processed} docs | "
                f"Chunks added: {total_chunks_added} (skipped: {total_chunks_skipped}) | "
                f"Rate: {rate:.1f} chunks/s | Elapsed: {int(elapsed // 60)}m {int(elapsed % 60):02d}s"
            )

    except KeyboardInterrupt:
        print("\n\n⚠️  Ingestion paused by user (Ctrl+C).")
        print("   All processed batches are safely stored in ChromaDB.")
        print("   Resume anytime with: PYTHONPATH=src python -m unipolicy ingest\n")
        status = "interrupted_by_user"

    elapsed_total = time.time() - start_time
    final_count = get_collection_count(vector_store)

    return {
        "total_documents_processed": total_docs_processed,
        "total_chunks_generated": total_chunks_generated,
        "already_indexed_chunks": total_chunks_skipped,
        "newly_indexed_chunks": total_chunks_added,
        "total_collection_chunks": final_count,
        "total_document_cycles": batch_idx,
        "elapsed_seconds": round(elapsed_total, 2),
        "status": status,
    }


def rebuild_collection(
    persist_directory: Optional[str] = None,
    collection_name: Optional[str] = None,
    embeddings: Optional[Embeddings] = None,
    chunks: Optional[List[Document]] = None,
    batch_size: Optional[int] = None,
    delay_between_batches: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> Tuple[Chroma, Dict[str, Any]]:
    """
    Safely delete and rebuild the target collection from scratch.

    Does NOT delete or modify other collections in ChromaDB (such as the legacy
    'unipolicy_documents' collection).

    Args:
        persist_directory: Directory for ChromaDB persistent storage.
        collection_name: Name of the collection to rebuild (default: config.COLLECTION_NAME).
        embeddings: Embedding model instance.
        chunks: Optional list of chunks to ingest immediately.
        batch_size: Ingestion batch size.
        delay_between_batches: Pacing delay.
        max_retries: Maximum retries.

    Returns:
        Tuple of (rebuilt Chroma vector store, ingestion stats dictionary).
    """
    persist_dir = persist_directory or config.CHROMA_DB_PATH
    coll_name = collection_name or config.COLLECTION_NAME
    emb = embeddings or get_embeddings()

    # Safely delete only the target collection
    try:
        existing = Chroma(
            collection_name=coll_name,
            embedding_function=emb,
            persist_directory=persist_dir,
        )
        existing.delete_collection()
        print(f"🗑️  Safely deleted collection '{coll_name}'")
    except Exception as e:
        print(f"ℹ️  No existing collection '{coll_name}' to delete ({e})")

    # Recreate fresh collection
    vector_store = get_vector_store(persist_dir, coll_name, emb)

    stats = {}
    if chunks is not None and len(chunks) > 0:
        stats = add_documents(
            vector_store=vector_store,
            chunks=chunks,
            batch_size=batch_size,
            delay_between_batches=delay_between_batches,
            skip_existing=False,
            max_retries=max_retries,
        )

    return vector_store, stats
