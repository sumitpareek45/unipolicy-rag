"""
Text Splitter for UniPolicy RAG application.

This module splits loaded documents into smaller text chunks. Chunking is
essential in RAG because:

1. Embedding models have input size limits and work best with focused text.
2. Smaller chunks allow the retriever to find more precise, relevant passages
   instead of returning entire long documents.
3. LLMs have context window limits — sending fewer, highly relevant chunks
   produces better answers than sending huge blocks of text.

We use LangChain's RecursiveCharacterTextSplitter, which tries to split on
natural boundaries (paragraphs, sentences, words) before falling back to
character-level splits.
"""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split documents into smaller chunks for embedding and retrieval.

    The splitter tries to break text at natural boundaries in this order:
    double newlines → single newlines → sentence endings → spaces → characters.

    Each chunk automatically inherits the metadata (doc_id, title, url, language)
    from its parent document, so we can always trace a chunk back to its source.

    Args:
        documents: List of LangChain Document objects to split.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.
                       Overlap helps preserve context at chunk boundaries.

    Returns:
        A list of smaller Document chunks with preserved metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        # Split hierarchy: try paragraphs first, then lines, sentences, words
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    # split_documents preserves metadata from the original documents
    chunks = splitter.split_documents(documents)

    # Add a chunk_index to each chunk's metadata so we can generate
    # deterministic IDs for ChromaDB (doc_id + chunk_index = unique ID)
    doc_chunk_counts: dict = {}
    for chunk in chunks:
        doc_id = chunk.metadata.get("doc_id", "unknown")
        if doc_id not in doc_chunk_counts:
            doc_chunk_counts[doc_id] = 0
        chunk.metadata["chunk_index"] = doc_chunk_counts[doc_id]
        doc_chunk_counts[doc_id] += 1

    print(f"✅ Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks
