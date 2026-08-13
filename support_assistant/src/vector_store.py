"""
Zepto Vector Store & Indexing Module.

Manages vector search index using FAISS or NumPy cosine similarity matrix with local persistence.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class ZeptoVectorStore:
    """Vector database implementation with FAISS / NumPy cosine fallback."""

    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.vectors = np.empty((0, embedding_dim), dtype=np.float32)
        self.chunks = []  # List of chunk dicts
        self.faiss_index = None

    def add_chunks(self, chunks: List[Dict], embeddings: np.ndarray):
        """Add text chunks and corresponding embedding vectors to vector store."""
        if len(chunks) == 0:
            return

        self.chunks.extend(chunks)
        if self.vectors.shape[0] == 0:
            self.vectors = embeddings
        else:
            self.vectors = np.vstack([self.vectors, embeddings])

        # Try building FAISS Index if faiss-cpu is installed
        try:
            import faiss
            self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)
            self.faiss_index.add(self.vectors)
            logger.info(f"Populated FAISS IndexFlatIP with {self.vectors.shape[0]} vectors.")
        except Exception:
            self.faiss_index = None
            logger.info(f"FAISS not available. Using NumPy Cosine Vector Store ({self.vectors.shape[0]} vectors).")

    def similarity_search(self, query_vector: np.ndarray, top_k: int = 3) -> List[Tuple[Dict, float]]:
        """Perform k-NN vector search using inner product / cosine similarity."""
        if len(self.chunks) == 0:
            return []

        # FAISS search
        if self.faiss_index is not None:
            q_vec = np.ascontiguousarray([query_vector], dtype=np.float32)
            scores, indices = self.faiss_index.search(q_vec, top_k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.chunks) and idx >= 0:
                    results.append((self.chunks[idx], float(score)))
            return results

        # NumPy Cosine Search
        q_norm = query_vector / (np.linalg.norm(query_vector) + 1e-10)
        sim_scores = np.dot(self.vectors, q_norm)
        top_indices = np.argsort(sim_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append((self.chunks[idx], float(sim_scores[idx])))

        return results

    def save(self, index_dir: str = "support_assistant/models/vector_index"):
        """Persist vector index and metadata payload locally."""
        out_path = Path(index_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        np.save(str(out_path / "vectors.npy"), self.vectors)
        with open(out_path / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2)

        logger.info(f"Persisted VectorStore ({len(self.chunks)} chunks) to {index_dir}")

    def load(self, index_dir: str = "support_assistant/models/vector_index") -> bool:
        """Load persisted index from local disk."""
        out_path = Path(index_dir)
        vec_file = out_path / "vectors.npy"
        chunk_file = out_path / "chunks.json"

        if not vec_file.exists() or not chunk_file.exists():
            return False

        self.vectors = np.load(str(vec_file))
        with open(chunk_file, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        try:
            import faiss
            self.faiss_index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.faiss_index.add(self.vectors)
        except Exception:
            self.faiss_index = None

        logger.info(f"Successfully loaded VectorStore ({len(self.chunks)} chunks) from {index_dir}")
        return True
