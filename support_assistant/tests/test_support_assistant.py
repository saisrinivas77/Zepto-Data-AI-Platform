"""
Unit and Integration Tests for Zepto Grounded GenAI Support Assistant.
"""

import pytest
import numpy as np

from support_assistant.src.document_loader import parse_frontmatter, load_policy_documents
from support_assistant.src.chunker import chunk_document, chunk_all_documents
from support_assistant.src.embeddings import ZeptoEmbeddingModel
from support_assistant.src.vector_store import ZeptoVectorStore
from support_assistant.src.retriever import ZeptoRetriever
from support_assistant.src.rag_chain import GroundedRAGChain


class FastTestEmbedder(ZeptoEmbeddingModel):
    """Fast deterministic embedding model for unit test execution."""
    def __init__(self):
        self.model_name = "test-fast-fallback"
        self.model = None

    def embed_texts(self, texts):
        return self._fallback_embed_texts(texts)


@pytest.fixture(scope="module")
def rag_components():
    """Module-level fixture to load documents, chunks, embeddings, and vector store fast."""
    docs = load_policy_documents()
    chunks = chunk_all_documents(docs)
    
    embedder = FastTestEmbedder()
    embeddings = embedder.embed_texts([c["text"] for c in chunks])
    
    vector_store = ZeptoVectorStore(embedding_dim=embeddings.shape[1])
    vector_store.add_chunks(chunks, embeddings)
    
    retriever = ZeptoRetriever(embedder=embedder, vector_store=vector_store, similarity_threshold=0.05)
    rag = GroundedRAGChain(retriever=retriever)
    
    return docs, chunks, embedder, vector_store, retriever, rag


def test_frontmatter_parsing():
    content = """---
document_name: Delivery Policy
category: Operations
source: Test
---
# Header
Body text content.
"""
    meta, body = parse_frontmatter(content)
    assert meta["document_name"] == "Delivery Policy"
    assert meta["category"] == "Operations"
    assert "Body text content" in body


def test_load_policy_documents(rag_components):
    docs, _, _, _, _, _ = rag_components
    assert len(docs) >= 5
    assert "content" in docs[0]
    assert "metadata" in docs[0]
    assert "document_name" in docs[0]["metadata"]


def test_chunking():
    doc = {
        "content": "Paragraph 1 test text.\n\nParagraph 2 test text.\n\nParagraph 3 test text.",
        "metadata": {"document_name": "Test Doc", "category": "Test"}
    }
    chunks = chunk_document(doc, chunk_size=50, chunk_overlap=10)
    assert len(chunks) >= 2
    assert "text" in chunks[0]
    assert chunks[0]["metadata"]["document_name"] == "Test Doc"


def test_embeddings(rag_components):
    _, _, embedder, _, _, _ = rag_components
    vecs = embedder.embed_texts(["Zepto delivery in 10 minutes", "UPI refund process"])
    assert vecs.shape[0] == 2
    assert vecs.shape[1] == 384


def test_vector_store_and_retriever(rag_components):
    _, _, _, _, retriever, _ = rag_components
    retrieved = retriever.retrieve_context("delivery SLA", top_k=2)
    assert len(retrieved) > 0
    assert "similarity_score" in retrieved[0]


def test_grounded_rag_chain_supported_query(rag_components):
    _, _, _, _, _, rag = rag_components
    res = rag.answer_query("How long does a refund take for UPI?")
    assert res["is_grounded"] is True
    assert len(res["sources"]) > 0
    assert "refund" in res["answer"].lower() or "bank" in res["answer"].lower() or "business days" in res["answer"].lower() or "according" in res["answer"].lower()


from support_assistant.src.rag_chain import GroundedRAGChain, is_fallback_response

def test_grounded_rag_chain_unsupported_query(rag_components):
    _, _, _, vector_store, _, _ = rag_components
    embedder = FastTestEmbedder()
    strict_retriever = ZeptoRetriever(embedder=embedder, vector_store=vector_store, similarity_threshold=0.99)
    strict_rag = GroundedRAGChain(retriever=strict_retriever)
    
    res = strict_rag.answer_query("What is the weather on Mars?")
    assert "do not contain information" in res["answer"]
    assert is_fallback_response(res["answer"]) is True
