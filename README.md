# UniPolicy – University of Kassel Policy Assistant

A terminal-based **Retrieval-Augmented Generation (RAG)** application that answers questions about University of Kassel policies, procedures, and services. UniPolicy demonstrates a complete, production-grade local RAG pipeline — from streaming document ingestion and local vector embeddings to grounded, source-attributed answer generation.

---

## Features

- **Local Dense Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` locally (384 dimensions) for both document chunking and query retrieval, eliminating embedding API costs, network dependencies, and rate limits.
- **Streaming & Resumable Ingestion**: Incrementally streams and chunks the 24,171-document dataset in configurable batches, keeping memory usage minimal and automatically resuming without duplicating chunks if interrupted.
- **Domain-Enriched Retrieval**: Employs targeted query normalization for administrative terminology (such as Erasmus staff/teaching mobility) to bridge vocabulary gaps without requiring database rebuilds.
- **Grounded Answer Generation**: Powered by **Google Gemini Flash**, strictly constrained to retrieved context with anti-hallucination guardrails and source attribution (document title and source URL).
- **Interactive Terminal Interface**: Single-question mode (`ask`) and multi-turn interactive session (`chat`).
- **Comprehensive Test Suite**: Automated unit and integration tests verifying loaders, splitters, local embeddings, vector stores, and the complete RAG pipeline.

---

## Architecture & RAG Workflow

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion Pipeline"]
        D["documents.jsonl.gz (24,171 docs)"] --> L["Streaming Document Loader"]
        L --> S["RecursiveCharacterTextSplitter (1000 / 200 overlap)"]
        S --> E["Local Embeddings (all-MiniLM-L6-v2)"]
        E --> C[("ChromaDB Collection: unipolicy_minilm (99,369 chunks)")]
    end

    subgraph QueryFlow ["2. Retrieval & Generation Workflow"]
        Q["User Question"] --> N["Query Normalization / Enrichment"]
        N --> QE["Generate Query Embedding"]
        QE --> CS["Cosine Similarity Search in ChromaDB"]
        C -.-> CS
        CS --> TOPK["Retrieve Top-K Relevant Chunks"]
        TOPK --> CTX["Build Formatted Context with Citations"]
        CTX --> LLM["Gemini Flash (Grounding & Anti-Hallucination)"]
        Q -.-> LLM
        LLM --> OUT["Terminal Output: Answer + Source Documents"]
    end
```

### Detailed Pipeline Steps:
1. **Streaming Load**: Loads compressed JSONL records (`doc_id`, `url`, `title`, `text`) in batches of 500 documents.
2. **Text Chunking**: Splits text into 1,000-character segments with 200-character overlap using `RecursiveCharacterTextSplitter`.
3. **Local Vector Embedding**: Encodes chunks into normalized 384-dimensional dense vectors using Sentence Transformers.
4. **Vector Storage**: Persists embeddings and chunk metadata into ChromaDB under the `unipolicy_minilm` collection.
5. **Targeted Retrieval**: Enriches domain-specific queries (e.g., Kassel staff mobility terms) and searches ChromaDB via cosine distance.
6. **Prompt Assembly & Generation**: Constructs a structured context block with source URLs, combines with the system prompt, and prompts Gemini Flash for a concise, verifiable response.

---

## Technology Stack

| Component | Technology | Description |
|---|---|---|
| **Language** | Python 3.12 | Core implementation |
| **Framework** | LangChain | RAG pipeline coordination and prompt templating |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Local 384-dimensional dense embeddings (PyTorch/Transformers) |
| **Vector DB** | ChromaDB (`langchain-chroma`) | Persistent vector database (`unipolicy_minilm` collection) |
| **LLM Generation** | Google Gemini Flash (`gemini-2.0-flash` / `gemini-1.5-flash`) | Context-grounded generation via `langchain-google-genai` |
| **Config** | `python-dotenv` | Twelve-factor configuration via `.env` |
| **Testing** | `pytest` | Unit and integration test suite |

---

## Prerequisites & Installation

### Prerequisites
- Python 3.12+
- A Google Gemini API key (for answer generation; free tier available at [Google AI Studio](https://aistudio.google.com/apikey))

### Installation

```bash
# 1. Clone repository and navigate into project directory
cd unipolicy-rag

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Environment Variable Configuration

Create a `.env` file in the `unipolicy-rag/` directory by copying `.env.example`:

```bash
cp .env.example .env
```

Configure the following variables in `.env`:

```env
# Required for answer generation
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.0-flash

# Local Sentence Transformers configuration (free, local inference)
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Dataset and ChromaDB paths
DATASET_PATH=~/.tira/extracted_datasets/None/retrieval-en-spot-check-20260816-training/input-data/documents.jsonl.gz
CHROMA_DB_PATH=chroma_db
COLLECTION_NAME=unipolicy_minilm

# Chunking & Retrieval parameters
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
RETRIEVAL_TOP_K=5

# Streaming ingestion settings
DOCUMENT_BATCH_SIZE=500
EMBEDDING_BATCH_SIZE=64
EMBEDDING_DELAY=0.0
MAX_RETRIES=5
MAX_DOCUMENTS=0
```

---

## Dataset Ingestion

The dataset consists of 24,171 official University of Kassel documents.

```bash
# Ingest full dataset (streaming, resumable)
PYTHONPATH=src python -m unipolicy ingest

# Ingest a limited subset for quick testing (e.g. 500 documents)
PYTHONPATH=src python -m unipolicy ingest --max-docs 500

# Force re-ingestion of already indexed chunks
PYTHONPATH=src python -m unipolicy ingest --force

# Rebuild target collection from scratch
PYTHONPATH=src python -m unipolicy rebuild

# Check collection statistics and chunk count
PYTHONPATH=src python -m unipolicy status
```

> [!NOTE]
> Ingestion is incremental and idempotent: if interrupted, re-running `ingest` detects previously indexed chunk IDs and resumes without re-embedding existing documents.

---

## Running the Application

### 1. Interactive Question-Answering Mode (Default)

Running `unipolicy` with no subcommands immediately launches the interactive session with the `You:` prompt:

```bash
unipolicy
# or:
PYTHONPATH=src python -m unipolicy
```

- Accepts natural-language questions continuously.
- Prompts with `You:`.
- Displays the grounded answer and source documents.
- Type `exit`, `quit`, or press `Ctrl+C` / `Ctrl+D` to terminate cleanly.

### 2. Single Question (One-shot)

You can ask questions directly from the command line without entering interactive mode:

```bash
# Directly without subcommands:
unipolicy "How do employees submit travel expense reports?"

# Or using the ask command:
unipolicy ask "How do employees submit travel expense reports?"

# With custom retrieval top-k (e.g. top 10 chunks):
unipolicy ask --top-k 10 "What documents are required for Erasmus staff mobility?"
```

### 3. Explicit Subcommands (Preserved)

```bash
# Interactive chat session
unipolicy chat

# View vector store statistics and model configuration
unipolicy status
```

---

## Example Questions

| Question | Focus Area | Expected Result |
|---|---|---|
| *"How do employees submit travel expense reports?"* | HR & Travel | Details SAP ESS business travel workflow and required attachments |
| *"What expenses are allowed under funded research projects?"* | Research Funding | Outlines direct project expenses vs. non-eligible basic equipment |
| *"How can researchers find funding opportunities?"* | Research Services | References research support, DFG/BMBF, and ERC programs |
| *"What documents are required for Erasmus staff mobility?"* | Staff Mobility (STT/STA) | Distinguishes documents required before and after mobility |
| *"What is the capital of France?"* | Out-of-Scope Control | Accurately returns: *"I could not find sufficient information in the available documents..."* |

---

## Running Tests

Execute the full automated test suite:

```bash
PYTHONPATH=src pytest tests/ -v
```

To run individual test modules:
```bash
PYTHONPATH=src pytest tests/test_local_embeddings.py -v
PYTHONPATH=src pytest tests/test_retriever.py -v
PYTHONPATH=src pytest tests/test_rag_pipeline.py -v
```

---

## Repository Structure

```
unipolicy-rag/
├── .env.example           # Template for environment configuration
├── .gitignore             # Excludes .env, venv/, chroma_db/, caches
├── README.md              # Project documentation and guide
├── requirements.txt       # Dependencies (langchain, chromadb, sentence-transformers, etc.)
├── src/
│   └── unipolicy/
│       ├── __init__.py    # Package metadata
│       ├── __main__.py    # CLI invocation entry point
│       ├── config.py      # Environment and parameter settings
│       ├── document_loader.py # Compressed JSONL loader with batch streaming
│       ├── text_splitter.py   # Recursive character chunking
│       ├── embeddings.py      # Local Sentence Transformers embedding wrapper
│       ├── vector_store.py    # ChromaDB indexing, streaming, and rebuild logic
│       ├── retriever.py       # Domain-enriched cosine similarity retriever
│       ├── rag_pipeline.py    # Context assembly and Gemini Flash answer generation
│       └── main.py            # CLI commands (ingest, rebuild, ask, chat, status)
└── tests/
    ├── conftest.py            # Shared fixtures and mock dataset chunks
    ├── test_document_loader.py
    ├── test_local_embeddings.py
    ├── test_rag_pipeline.py
    ├── test_retriever.py
    ├── test_text_splitter.py
    └── test_vector_store.py
```
