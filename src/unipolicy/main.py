"""
Main entry point for the UniPolicy RAG application.

Provides a command-line interface with the following commands:
    ingest   – Stream documents, chunk, embed locally, and store in ChromaDB (resumable)
    rebuild  – Safely delete and rebuild the vector store from scratch
    ask      – Answer a single question with retrieved sources (uses Gemini Flash for generation)
    chat     – Start an interactive Q&A session (default)
    status   – Show vector store statistics

Usage:
    PYTHONPATH=src python -m unipolicy ingest
    PYTHONPATH=src python -m unipolicy rebuild
    PYTHONPATH=src python -m unipolicy ask "How do employees submit travel expense reports?"
    PYTHONPATH=src python -m unipolicy chat
    PYTHONPATH=src python -m unipolicy status
"""

import argparse
import os
import sys
from typing import Any, Dict

from langchain_google_genai import ChatGoogleGenerativeAI

from unipolicy import config
from unipolicy.document_loader import iter_document_batches
from unipolicy.vector_store import (
    get_embeddings,
    get_vector_store,
    get_collection_count,
    ingest_dataset_streaming,
    rebuild_collection,
)
from unipolicy.rag_pipeline import run_rag_pipeline


# ---------------------------------------------------------------------------
# Helpers & Validation
# ---------------------------------------------------------------------------


def validate_api_key():
    """Check that the Gemini API key is configured for LLM answer generation."""
    if not config.GEMINI_API_KEY:
        print("❌ Error: GEMINI_API_KEY is not set.")
        print("   Please add it to your .env file:")
        print("   GEMINI_API_KEY=your_api_key_here")
        sys.exit(1)


def validate_dataset():
    """Check that the dataset file exists."""
    if not os.path.exists(config.DATASET_PATH):
        print(f"❌ Error: Dataset not found at: {config.DATASET_PATH}")
        print("   Please check the DATASET_PATH in your .env file.")
        sys.exit(1)


def print_summary_table(stats: Dict[str, Any], title: str = "INGESTION SUMMARY"):
    """Display a clean, formatted summary of an ingestion or rebuild operation."""
    print("\n" + "=" * 58)
    print(f"   {title}")
    print("=" * 58)
    print(f"   Status:                      {stats.get('status', 'N/A').upper()}")
    if "total_documents_processed" in stats:
        print(f"   Source documents processed:  {stats.get('total_documents_processed', 0):,}")
    if "total_chunks_generated" in stats:
        print(f"   Total chunks generated:      {stats.get('total_chunks_generated', 0):,}")
    print(f"   Previously indexed chunks:   {stats.get('already_indexed_chunks', 0):,}")
    print(f"   Newly embedded chunks:       {stats.get('newly_indexed_chunks', 0):,}")
    print(f"   Total in collection:         {stats.get('total_collection_chunks', 0):,}")
    if "total_document_cycles" in stats:
        print(f"   Document streaming cycles:   {stats.get('total_document_cycles', 0):,}")
    print(f"   Total elapsed time:          {stats.get('elapsed_seconds', 0.0):.1f}s")
    print("=" * 58 + "\n")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_ingest(args):
    """
    Ingest documents into ChromaDB using local Sentence Transformers embeddings.
    Processes documents incrementally in streaming batches to avoid high RAM usage.
    """
    validate_dataset()

    embeddings = get_embeddings()
    vector_store = get_vector_store(
        config.CHROMA_DB_PATH, config.COLLECTION_NAME, embeddings
    )

    current_count = get_collection_count(vector_store)
    if current_count > 0 and not getattr(args, "force", False):
        print(f"ℹ️  Collection '{config.COLLECTION_NAME}' currently contains {current_count:,} chunks.")
        print("   Checking for unindexed chunks (resuming ingestion)...")

    max_docs = args.max_docs if getattr(args, "max_docs", None) is not None else config.MAX_DOCUMENTS
    doc_batch_size = getattr(args, "doc_batch_size", None) or config.DOCUMENT_BATCH_SIZE
    embedding_batch_size = getattr(args, "batch_size", None) or config.EMBEDDING_BATCH_SIZE
    skip_existing = not getattr(args, "force", False)

    stats = ingest_dataset_streaming(
        vector_store=vector_store,
        dataset_path=config.DATASET_PATH,
        doc_batch_size=doc_batch_size,
        max_documents=max_docs,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        embedding_batch_size=embedding_batch_size,
        skip_existing=skip_existing,
    )

    print_summary_table(stats, title="INGESTION SUMMARY")


def cmd_rebuild(args):
    """
    Rebuild the target collection from scratch.
    Safely deletes only the target collection (preserving legacy collections).
    """
    validate_dataset()

    max_docs = args.max_docs if getattr(args, "max_docs", None) is not None else config.MAX_DOCUMENTS
    doc_batch_size = getattr(args, "doc_batch_size", None) or config.DOCUMENT_BATCH_SIZE
    embedding_batch_size = getattr(args, "batch_size", None) or config.EMBEDDING_BATCH_SIZE

    print(f"\n🔄 Rebuilding vector store collection '{config.COLLECTION_NAME}'...")
    embeddings = get_embeddings()

    # Safely clear the target collection
    vector_store, _ = rebuild_collection(
        persist_directory=config.CHROMA_DB_PATH,
        collection_name=config.COLLECTION_NAME,
        embeddings=embeddings,
    )

    # Ingest streaming
    stats = ingest_dataset_streaming(
        vector_store=vector_store,
        dataset_path=config.DATASET_PATH,
        doc_batch_size=doc_batch_size,
        max_documents=max_docs,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        embedding_batch_size=embedding_batch_size,
        skip_existing=False,
    )

    print_summary_table(stats, title="REBUILD SUMMARY")


def cmd_ask(args):
    """Answer a single question and display source attribution."""
    validate_api_key()

    embeddings = get_embeddings()
    vector_store = get_vector_store(
        config.CHROMA_DB_PATH, config.COLLECTION_NAME, embeddings
    )

    count = get_collection_count(vector_store)
    if count == 0:
        print(f"❌ Collection '{config.COLLECTION_NAME}' is empty. Please run ingestion first:")
        print("   PYTHONPATH=src python -m unipolicy ingest")
        sys.exit(1)

    llm = ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=0.3,
    )

    question = args.question.strip()
    top_k = args.top_k or config.RETRIEVAL_TOP_K

    print(f"\n📝 Question: {question}")
    print(f"🔍 Searching '{config.COLLECTION_NAME}' with local MiniLM embeddings (top_{top_k})...\n")

    result = run_rag_pipeline(vector_store, llm, question, top_k=top_k)

    print(f"💡 Answer:\n")
    print(result["answer"])

    if result["sources"]:
        print(f"\n📚 Sources ({len(result['sources'])} documents):")
        for i, source in enumerate(result["sources"], 1):
            print(f"   {i}. {source['title']}")
            if source["url"]:
                print(f"      🔗 {source['url']}")
    print()


def interactive_loop(
    vector_store,
    llm,
    top_k: int = 5,
    input_fn=input,
    print_fn=print,
):
    """
    Run the interactive question-answering loop.

    Accepts natural-language questions via input_fn, executes the RAG pipeline,
    and displays answers and sources. Exits gracefully on 'exit', 'quit', 'q',
    Ctrl+C (KeyboardInterrupt), or EOF (EOFError).
    """
    while True:
        try:
            question = input_fn("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print_fn("\n\nGoodbye! 👋")
            break

        if not question:
            continue

        if question.lower() in ("exit", "quit", "q"):
            print_fn("Goodbye! 👋")
            break

        try:
            print_fn("\n🔍 Searching relevant documents...\n")
            result = run_rag_pipeline(
                vector_store, llm, question, top_k=top_k
            )

            print_fn("💡 Answer:\n")
            print_fn(result["answer"])

            if result.get("sources"):
                print_fn(f"\n📚 Sources ({len(result['sources'])} documents):")
                for i, source in enumerate(result["sources"], 1):
                    print_fn(f"   {i}. {source['title']}")
                    if source.get("url"):
                        print_fn(f"      🔗 {source['url']}")
            print_fn()

        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
                print_fn("\n⚠️  Gemini API Quota Exceeded for LLM generation.")
                print_fn("   Please check your GEMINI_API_KEY in .env.\n")
            else:
                print_fn(f"\n❌ Error: {e}")
                print_fn("   Please try again with a different question.\n")


def cmd_chat(args=None):
    """Start the interactive question-answering mode (default experience)."""
    validate_api_key()

    embeddings = get_embeddings()
    vector_store = get_vector_store(
        config.CHROMA_DB_PATH, config.COLLECTION_NAME, embeddings
    )

    count = get_collection_count(vector_store)
    if count == 0:
        print(f"❌ Collection '{config.COLLECTION_NAME}' is empty. Please run ingestion first:")
        print("   PYTHONPATH=src python -m unipolicy ingest")
        sys.exit(1)

    llm = ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=0.3,
    )

    top_k = getattr(args, "top_k", None) or config.RETRIEVAL_TOP_K

    print()
    print("=" * 65)
    print("   UniPolicy – University of Kassel Policy Assistant")
    print("=" * 65)
    print(f"   📚 {count:,} document chunks loaded from '{config.COLLECTION_NAME}'")
    print(f"   🧠 Embedding model: {config.EMBEDDING_MODEL} (Local, 384-dim)")
    print(f"   🤖 Chat model:      {config.GEMINI_MODEL} (Generation only)")
    print(f"   🔍 Retrieving top {top_k} chunks per query")
    print("-" * 65)
    print("   Ask any question about university policies and procedures.")
    print("   Type 'exit' or 'quit' to end the session.")
    print("=" * 65)
    print()

    interactive_loop(vector_store, llm, top_k=top_k)


def cmd_status(args):
    """Show the current status of the vector store and embedding configuration."""
    embeddings = get_embeddings()
    vector_store = get_vector_store(
        config.CHROMA_DB_PATH, config.COLLECTION_NAME, embeddings
    )

    count = get_collection_count(vector_store)

    # Check legacy collection status if present
    legacy_store = get_vector_store(
        config.CHROMA_DB_PATH, "unipolicy_documents", embeddings
    )
    legacy_count = get_collection_count(legacy_store)

    print("\n📊 UniPolicy Vector Store Status")
    print("=" * 55)
    print(f"   Active collection:     {config.COLLECTION_NAME}")
    print(f"   ChromaDB path:         {config.CHROMA_DB_PATH}")
    print(f"   Document chunks:       {count:,}")
    print(f"   Embedding provider:    {config.EMBEDDING_PROVIDER} (Local)")
    print(f"   Embedding model:       {config.EMBEDDING_MODEL}")
    print(f"   Embedding dimension:   384")
    print(f"   LLM Chat model:        {config.GEMINI_MODEL} (Generation only)")
    print(f"   Chunk size:            {config.CHUNK_SIZE}")
    print(f"   Chunk overlap:         {config.CHUNK_OVERLAP}")
    print(f"   Top-K retrieval:       {config.RETRIEVAL_TOP_K}")
    print(f"   Doc batch size (RAM):  {config.DOCUMENT_BATCH_SIZE}")
    print(f"   Embed batch size:      {config.EMBEDDING_BATCH_SIZE}")
    if legacy_count > 0:
        print(f"   Legacy collection:     unipolicy_documents ({legacy_count:,} chunks preserved)")
    print("=" * 55 + "\n")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main(argv=None):
    """Parse command-line arguments and run the appropriate command."""
    if argv is None:
        argv = sys.argv[1:]

    # If the user passed a direct question without a subcommand (e.g. unipolicy "question"):
    if argv and argv[0] not in (
        "ingest",
        "rebuild",
        "ask",
        "chat",
        "status",
        "-h",
        "--help",
    ):
        argv = ["ask"] + argv

    parser = argparse.ArgumentParser(
        prog="unipolicy",
        description="UniPolicy – University of Kassel Policy Assistant (RAG)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  unipolicy                                  # Start interactive Q&A mode (default)
  unipolicy ask "How do I submit expenses?"  # Ask a single question
  unipolicy "How do I submit expenses?"      # Direct question without 'ask'
  unipolicy chat                             # Interactive chat session
  unipolicy status                           # View database stats
  PYTHONPATH=src python -m unipolicy         # Default interactive Q&A mode
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ingest command
    ingest_parser = subparsers.add_parser(
        "ingest", help="Ingest documents into ChromaDB (resumable streaming)"
    )
    ingest_parser.add_argument(
        "--force", action="store_true", help="Force re-ingestion of all chunks without skipping"
    )
    ingest_parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Maximum documents to ingest (0 = all, default: from config)",
    )
    ingest_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Batch size for embedding calls (default: {config.EMBEDDING_BATCH_SIZE})",
    )
    ingest_parser.add_argument(
        "--doc-batch-size",
        type=int,
        default=None,
        help=f"Number of documents loaded into RAM per streaming cycle (default: {config.DOCUMENT_BATCH_SIZE})",
    )
    ingest_parser.set_defaults(func=cmd_ingest)

    # rebuild command
    rebuild_parser = subparsers.add_parser(
        "rebuild", help="Rebuild the vector store from scratch"
    )
    rebuild_parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Maximum documents to ingest (0 = all, default: from config)",
    )
    rebuild_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Batch size for embedding calls (default: {config.EMBEDDING_BATCH_SIZE})",
    )
    rebuild_parser.add_argument(
        "--doc-batch-size",
        type=int,
        default=None,
        help=f"Number of documents loaded into RAM per streaming cycle (default: {config.DOCUMENT_BATCH_SIZE})",
    )
    rebuild_parser.set_defaults(func=cmd_rebuild)

    # ask command
    ask_parser = subparsers.add_parser(
        "ask", help="Ask a single question and display answer and sources"
    )
    ask_parser.add_argument(
        "question", type=str, help="The question to ask UniPolicy"
    )
    ask_parser.add_argument(
        "--top-k", type=int, default=None, help=f"Number of chunks to retrieve (default: {config.RETRIEVAL_TOP_K})"
    )
    ask_parser.set_defaults(func=cmd_ask)

    # chat command
    chat_parser = subparsers.add_parser(
        "chat", help="Start interactive Q&A chat (same as default unipolicy invocation)"
    )
    chat_parser.add_argument(
        "--top-k", type=int, default=None, help=f"Number of chunks to retrieve (default: {config.RETRIEVAL_TOP_K})"
    )
    chat_parser.set_defaults(func=cmd_chat)

    # status command
    status_parser = subparsers.add_parser(
        "status", help="Show vector store status"
    )
    status_parser.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)

    if not args.command:
        cmd_chat(args)
    else:
        args.func(args)


if __name__ == "__main__":
    main()
