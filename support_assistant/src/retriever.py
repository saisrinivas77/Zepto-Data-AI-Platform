"""
Zepto Semantic Retriever Module.

Combines embedding query generation and vector store search to retrieve top relevant context chunks.
"""

import logging
from typing import Dict, List, Tuple
from support_assistant.src.embeddings import ZeptoEmbeddingModel
from support_assistant.src.vector_store import ZeptoVectorStore

logger = logging.getLogger(__name__)


class ZeptoRetriever:
    """Semantic Retriever for Zepto Customer Policy Knowledge Base."""

    def __init__(
        self,
        embedder: ZeptoEmbeddingModel,
        vector_store: ZeptoVectorStore,
        similarity_threshold: float = 0.20
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.similarity_threshold = similarity_threshold

    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict]:
        """Embed query, retrieve top_k chunks, apply thresholding, and format context objects."""
        if not query or not query.strip():
            return []

        query_vector = self.embedder.embed_query(query)
        results = self.vector_store.similarity_search(query_vector, top_k=top_k)

        retrieved_chunks = []
        for chunk, score in results:
            if score >= self.similarity_threshold:
                retrieved_chunks.append({
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "similarity_score": round(float(score), 4)
                })

        logger.info(f"Retrieved {len(retrieved_chunks)} relevant chunks for query: '{query[:40]}...'")
        return retrieved_chunks
