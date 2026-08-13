"""
Zepto ChromaDB Vector Store Module (/support_assistant).

Embeds documents using sentence-transformers/all-MiniLM-L6-v2 and stores them in ChromaDB.
Performs semantic k-NN vector retrieval.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple
import chromadb
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("VectorStore")


class ZeptoChromaVectorStore:
    """ChromaDB Vector Store Manager using sentence-transformers/all-MiniLM-L6-v2."""

    def __init__(self, collection_name: str = "zepto_policies", persist_dir: str = "support_assistant/data/chroma"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize sentence-transformers model
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Initialize ChromaDB Ephemeral/Persistent client
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def load_and_index_documents(self, docs_dir: str = "support_assistant/documents/"):
        """Load all 8 corpus documents from txt/md files and index into ChromaDB."""
        docs_path = Path(docs_dir)
        if not docs_path.exists():
            logger.error(f"Documents directory {docs_dir} not found.")
            return 0

        files = sorted(list(docs_path.glob("doc_*.txt")) + list(docs_path.glob("doc_*.md")))
        if not files:
            files = sorted(list(docs_path.glob("*.txt")) + list(docs_path.glob("*.md")))

        documents = []
        metadatas = []
        ids = []

        for idx, fpath in enumerate(files, 1):
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read().strip()
            
            doc_id = f"doc_{idx:02d}"
            documents.append(content)
            metadatas.append({"doc_id": doc_id, "file_name": fpath.name})
            ids.append(doc_id)

        if documents:
            embeddings = self.embedder.encode(documents).tolist()
            # Upsert into ChromaDB
            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
            logger.info(f"Indexed {len(documents)} documents into ChromaDB collection '{self.collection.name}'")

        return len(documents)

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """Perform semantic cosine retrieval against ChromaDB collection."""
        query_emb = self.embedder.encode([query]).tolist()
        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=top_k
        )

        retrieved_chunks = []
        if results and "documents" in results and results["documents"]:
            docs = results["documents"][0]
            ids = results["ids"][0]
            metas = results["metadatas"][0] if "metadatas" in results else [{}] * len(docs)
            distances = results["distances"][0] if "distances" in results else [0.0] * len(docs)

            for d, doc_id, meta, dist in zip(docs, ids, metas, distances):
                retrieved_chunks.append({
                    "id": doc_id,
                    "text": d,
                    "metadata": meta,
                    "distance": float(dist)
                })

        logger.info(f"Retrieved {len(retrieved_chunks)} chunks for query: '{query}'")
        return retrieved_chunks


if __name__ == "__main__":
    store = ZeptoChromaVectorStore()
    store.load_and_index_documents()
    res = store.retrieve("What is Zepto's delivery fee?")
    print("Retrieved:", res)
