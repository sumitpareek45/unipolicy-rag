"""
Local Embeddings module for UniPolicy RAG application.

Provides local embedding generation using `sentence-transformers/all-MiniLM-L6-v2`.
Eliminates API costs and rate limits by running embedding inference entirely locally
on CPU or Apple Silicon (MPS).

Key features:
- Generates 384-dimensional normalized dense vector representations.
- Model instance caching (singleton) to avoid reloading model weights per request.
- Consistent L2 normalization for documents and query vectors.
- LangChain Embeddings interface compatibility (`embed_documents`, `embed_query`).
"""

import os
from typing import Dict, List, Optional

from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

# Default model name
DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Global cache for loaded SentenceTransformer models to avoid redundant initialization
_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


def get_sentence_transformer(
    model_name: str = DEFAULT_LOCAL_MODEL,
    device: Optional[str] = None,
) -> SentenceTransformer:
    """
    Get or load a cached SentenceTransformer model instance.

    Reuses loaded models in memory across multiple requests to ensure
    high performance and low memory overhead.

    Args:
        model_name: HuggingFace model identifier.
        device: Target computation device (e.g. "cpu", "mps", "cuda").

    Returns:
        A loaded SentenceTransformer instance.
    """
    cache_key = f"{model_name}_{device}"
    if cache_key not in _MODEL_CACHE:
        try:
            # Prefer cached offline files first for fast startup
            _MODEL_CACHE[cache_key] = SentenceTransformer(
                model_name,
                device=device,
                local_files_only=True,
            )
        except Exception:
            # Fall back to standard loader if not yet cached locally
            _MODEL_CACHE[cache_key] = SentenceTransformer(
                model_name,
                device=device,
            )
    return _MODEL_CACHE[cache_key]


class LocalHuggingFaceEmbeddings(Embeddings):
    """
    Local embedding component wrapping SentenceTransformer.

    Implements the LangChain Embeddings interface to generate 384-dimensional
    normalized embeddings for all-MiniLM-L6-v2.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_LOCAL_MODEL,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        device: Optional[str] = None,
    ):
        """
        Initialize the local embedding model.

        Args:
            model_name: Sentence Transformers model name (default: all-MiniLM-L6-v2).
            batch_size: Batch size for model.encode.
            normalize_embeddings: Whether to apply L2 normalization (cosine distance).
            device: Computation device ("cpu", "mps", "cuda", or None for auto).
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self._model = get_sentence_transformer(model_name=model_name, device=device)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of document strings.

        Args:
            texts: List of document strings to embed.

        Returns:
            List of 384-dimensional float vectors.
        """
        if not texts:
            return []

        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """
        Generate an embedding for a single query string using the exact same model.

        Args:
            text: Query string.

        Returns:
            A 384-dimensional float vector.
        """
        return self.embed_documents([text])[0]

