"""
Zepto Text Embeddings Module.

Generates dense vector embeddings using SentenceTransformers (all-MiniLM-L6-v2)
with fallback embedding capabilities.
"""

import logging
from typing import List, Union
import numpy as np

logger = logging.getLogger(__name__)


class ZeptoEmbeddingModel:
    """Embedding model wrapper using SentenceTransformers with local fallback."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._init_model()

    def _init_model(self):
        """Initialize SentenceTransformer model if available."""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer embedding model: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name)
            logger.info("SentenceTransformer model initialized successfully.")
        except Exception as e:
            logger.warning(f"Could not initialize SentenceTransformer model ({e}). Using normalized vector fallback.")
            self.model = None

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate normalized floating point embeddings for list of texts."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        if self.model is not None:
            try:
                embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                return embeddings.astype(np.float32)
            except Exception as e:
                logger.warning(f"Transformer encoding failed ({e}). Falling back to feature hashing embeddings.")

        # Fallback pseudo-embedding generator (384-dimensional normalized TF-IDF feature hash)
        return self._fallback_embed_texts(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding vector for a single search query."""
        vecs = self.embed_texts([query])
        return vecs[0]

    def _fallback_embed_texts(self, texts: List[str], dim: int = 384) -> np.ndarray:
        """Deterministic 384-dim normalized bag-of-words hash embedding for offline execution."""
        matrix = []
        for text in texts:
            vec = np.zeros(dim, dtype=np.float32)
            words = text.lower().split()
            for w in words:
                idx = abs(hash(w)) % dim
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            matrix.append(vec)
        return np.array(matrix, dtype=np.float32)
