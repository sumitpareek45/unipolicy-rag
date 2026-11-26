"""
Configuration module for UniPolicy RAG application.

Loads settings from environment variables (.env file) and provides
sensible defaults. All configurable parameters are defined here so
they can be adjusted without changing application code.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file in the project root
load_dotenv()

# ---------------------------------------------------------------------------
# API Keys (Exclusively for LLM Answer Generation)
# ---------------------------------------------------------------------------
# Google Gemini API key. Required for answer generation with Gemini Flash.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ---------------------------------------------------------------------------
# LLM Generation Model Configuration
# ---------------------------------------------------------------------------
# Gemini model used exclusively for generating answers (chat/completion)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

# ---------------------------------------------------------------------------
# Embedding Configuration (Local Sentence Transformers)
# ---------------------------------------------------------------------------
# Embedding provider: "local" (default, free, no rate limits) or "gemini"
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local")

# Embedding model identifier
# Default: sentence-transformers/all-MiniLM-L6-v2 (384-dimensional dense vectors)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# Legacy Gemini embedding model setting (preserved for backward compatibility)
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")

# ---------------------------------------------------------------------------
# Dataset Configuration
# ---------------------------------------------------------------------------
# Path to the compressed JSONL dataset file containing university documents.
# The ~ (tilde) is expanded to the user's home directory automatically.
DATASET_PATH = os.path.expanduser(
    os.getenv(
        "DATASET_PATH",
        "~/.tira/extracted_datasets/None/retrieval-en-spot-check-20260816-training/input-data/documents.jsonl.gz",
    )
)

# ---------------------------------------------------------------------------
# ChromaDB Configuration
# ---------------------------------------------------------------------------
# Directory where ChromaDB stores its persistent vector database files
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "chroma_db")

# Name of the collection within ChromaDB.
# Default: unipolicy_minilm (dedicated collection for all-MiniLM-L6-v2 embeddings).
# The legacy collection 'unipolicy_documents' remains preserved in chroma_db/.
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "unipolicy_minilm")

# ---------------------------------------------------------------------------
# Text Splitting Configuration
# ---------------------------------------------------------------------------
# Maximum number of characters per text chunk.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))

# Number of characters that overlap between consecutive chunks.
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# ---------------------------------------------------------------------------
# Retrieval Configuration
# ---------------------------------------------------------------------------
# Number of most-similar document chunks to retrieve for each query.
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))

# ---------------------------------------------------------------------------
# Ingestion & Batching Configuration
# ---------------------------------------------------------------------------
# Number of chunks to embed per local batch (default: 64)
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))

# Delay in seconds between embedding batches (0.0 for local embeddings)
EMBEDDING_DELAY = float(os.getenv("EMBEDDING_DELAY", "0.0"))

# Number of source documents to load and process in a single streaming cycle
# Prevents loading all 24,171 records / 99,369 chunks into memory simultaneously
DOCUMENT_BATCH_SIZE = int(os.getenv("DOCUMENT_BATCH_SIZE", "500"))

# Maximum retry attempts per batch on transient failures
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))

# ---------------------------------------------------------------------------
# Document Loading Limit
# ---------------------------------------------------------------------------
# Maximum number of documents to load from the dataset.
# Set to 0 to load all documents (default).
MAX_DOCUMENTS = int(os.getenv("MAX_DOCUMENTS", "0"))
