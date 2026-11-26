"""
Document Loader for UniPolicy RAG application.

This module reads the University of Kassel document dataset from a
compressed JSONL file and converts each record into a LangChain
Document object. This is the first step in the RAG pipeline:
raw data must be loaded and structured before it can be chunked,
embedded, and stored in a vector database.

The dataset is a gzip-compressed JSON Lines file where each line
is a JSON object representing one university webpage/document.
"""

import gzip
import json
from typing import Generator, List

from langchain_core.documents import Document


def iter_document_batches(
    dataset_path: str,
    batch_size: int = 500,
    max_documents: int = 0,
) -> Generator[List[Document], None, None]:
    """
    Yield batches of documents from the compressed JSONL file.

    Enables memory-efficient streaming ingestion: documents are read,
    chunked, embedded, and saved in manageable batches without loading
    all 24,171 records / 99,369 chunks into memory simultaneously.

    Args:
        dataset_path: Path to the .jsonl.gz file.
        batch_size: Number of documents to collect per batch.
        max_documents: Maximum total documents to load. 0 means load all.

    Yields:
        Lists of LangChain Document objects (length <= batch_size).
    """
    current_batch = []
    total_yielded = 0

    with gzip.open(dataset_path, "rt", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if max_documents > 0 and total_yielded + len(current_batch) >= max_documents:
                break

            try:
                record = json.loads(line.strip())
            except json.JSONDecodeError:
                continue

            text = (record.get("content") or "").strip()
            if not text:
                text = (record.get("text") or "").strip()
            if not text:
                continue

            metadata = {
                "doc_id": record.get("doc_id", f"unknown_{line_num}"),
                "title": record.get("title", ""),
                "url": record.get("url", ""),
                "language": record.get("language", ""),
            }

            doc = Document(page_content=text, metadata=metadata)
            current_batch.append(doc)

            if len(current_batch) >= batch_size:
                yield current_batch
                total_yielded += len(current_batch)
                current_batch = []

    if current_batch:
        yield current_batch


def load_documents(dataset_path: str, max_documents: int = 0) -> List[Document]:
    """
    Load documents from a compressed JSONL (.jsonl.gz) file into a list.

    Each JSON record is expected to have the following fields:
        - doc_id:   Unique document identifier
        - url:      Original webpage URL
        - language: Document language (e.g., "en", "de")
        - title:    Webpage title
        - content:  Main document content
        - text:     Alternative text representation

    The function prefers the 'content' field for page content. If 'content'
    is empty, it falls back to the 'text' field. This avoids indexing
    duplicate copies of the same information.

    Args:
        dataset_path: Path to the .jsonl.gz file.
        max_documents: Maximum number of documents to load. 0 means load all.

    Returns:
        A list of LangChain Document objects with metadata.
    """
    documents = []
    skipped = 0

    print(f"Reading dataset from: {dataset_path}")

    with gzip.open(dataset_path, "rt", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            # Stop if we've reached the maximum document limit
            if max_documents > 0 and len(documents) >= max_documents:
                break

            # Parse the JSON record, skip malformed lines
            try:
                record = json.loads(line.strip())
            except json.JSONDecodeError:
                skipped += 1
                continue

            # Extract text content: prefer 'content', fall back to 'text'
            text = (record.get("content") or "").strip()
            if not text:
                text = (record.get("text") or "").strip()

            # Skip records with no usable text content
            if not text:
                skipped += 1
                continue

            # Preserve metadata for source attribution in answers
            metadata = {
                "doc_id": record.get("doc_id", f"unknown_{line_num}"),
                "title": record.get("title", ""),
                "url": record.get("url", ""),
                "language": record.get("language", ""),
            }

            # Create a LangChain Document object
            doc = Document(page_content=text, metadata=metadata)
            documents.append(doc)

    print(f"✅ Loaded {len(documents)} documents ({skipped} skipped)")
    return documents
