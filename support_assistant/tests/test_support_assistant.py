"""
Unit and Integration Tests for Zepto Grounded GenAI Support Assistant (/support_assistant).
"""

import pytest
import os
from fastapi.testclient import TestClient

from support_assistant.src.schema import AskRequest, AskResponse, StructuredPromptTemplate
from support_assistant.src.vector_store import ZeptoChromaVectorStore
from support_assistant.src.graph import ZeptoSupportGraph
from support_assistant.app import app


@pytest.fixture(scope="module")
def support_components():
    vector_store = ZeptoChromaVectorStore()
    vector_store.load_and_index_documents()
    graph = ZeptoSupportGraph(vector_store=vector_store)
    client = TestClient(app)
    return vector_store, graph, client


def test_corpus_indexing(support_components):
    vector_store, _, _ = support_components
    assert vector_store.collection.count() >= 8


def test_structured_prompt_template():
    prompt = StructuredPromptTemplate.format_prompt(
        query="What is the refund policy?",
        context="Approved refunds are credited within 3-5 days."
    )
    assert "ROLE:" in prompt
    assert "NEGATIVE CONSTRAINT:" in prompt
    assert "Example:" in prompt
    assert "What is the refund policy?" in prompt


def test_policy_query_routing_and_retrieval(support_components):
    _, graph, _ = support_components
    # Policy query containing keyword "refund"
    response = graph.run("What is Zepto's policy regarding refunds for spoiled items?")
    assert "answer" in response
    assert len(response["sources"]) > 0
    assert response["confidence"] == 1.0
    assert "Based on the retrieved context:" in response["answer"]


def test_general_query_routing_and_canned_answer(support_components):
    _, graph, _ = support_components
    # General query without policy keywords
    response = graph.run("What is the capital of France?")
    assert "answer" in response
    assert response["sources"] == []
    assert response["confidence"] == 1.0
    assert "I can only answer questions about Zepto policies right now." in response["answer"]


def test_fastapi_endpoints(support_components):
    _, _, client = support_components
    
    # Test health check
    res_health = client.get("/")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "healthy"

    # Test POST /ask policy query
    res_policy = client.post("/ask", json={"query": "How long does delivery take?"})
    assert res_policy.status_code == 200
    data_policy = res_policy.json()
    assert "answer" in data_policy
    assert len(data_policy["sources"]) > 0

    # Test POST /ask general query
    res_general = client.post("/ask", json={"query": "Who is the president of Mars?"})
    assert res_general.status_code == 200
    data_general = res_general.json()
    assert data_general["sources"] == []
    assert "I can only answer questions about Zepto policies" in data_general["answer"]
