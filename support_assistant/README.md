# 🤖 Module 3 — Support Assistant (`/support_assistant`)

## Subsystem Overview
Module 3 implements a production-grade, grounded zero-hallucination GenAI Support Automation Subsystem for Zepto. The architecture features an 8-document policy corpus in `documents/`, `sentence-transformers/all-MiniLM-L6-v2` embeddings indexed inside a local ChromaDB vector store, a structured prompt template adhering to the role-context-task-format-length skeleton with negative constraints and a few-shot example, a 3-node LangGraph `StateGraph` flow (`classify_intent`, `retrieve_and_answer`, `direct_answer`) gated by environment variable `MOCK_LLM` (default `1`), validated Pydantic `AskRequest` and `AskResponse` JSON models, a FastAPI REST API (`POST /ask`), and a containerized local Dockerfile (`CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]`).

## Subsystem Architecture & Components

1. **Policy Corpus (`documents/`)**:
   - `doc_01.txt`: Delivery Policy (10-30 min window, fee structure, priority delivery)
   - `doc_02.txt`: Returns & Refunds (24h perishable / 7d non-perishable return policy)
   - `doc_03.txt`: Membership Tiers (Basic, Zepto Pass INR 49, Zepto Pass+ INR 99)
   - `doc_04.txt`: Order Tracking (Live map, 20 min delay alert protocol)
   - `doc_05.txt`: Order Cancellation Policy (Cancel within 2 mins before packing)
   - `doc_06.txt`: Damaged or Missing Items (Replacement / refund policy, INR 1000 photo rule)
   - `doc_07.txt`: Gift Cards (Fixed denominations INR 100-1000, 1 year validity)
   - `doc_08.txt`: Customer Support Hours (24/7 in-app chat under 2 min response)

2. **Vector Store (`vector_store.py`)**:
   - Local ChromaDB collection `zepto_policies`.
   - Embeds text using `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional vector space).
   - Performs semantic k-NN cosine similarity retrieval.

3. **LangGraph StateGraph Engine (`graph.py`)**:
   - `TypedDict` state tracking `query`, `intent`, `retrieved_chunks`, `response`.
   - **Node 1: `classify_intent`**: Keyword heuristic routing query $\rightarrow$ `policy_question` vs `general_question`. Keywords: `delivery`, `return`, `refund`, `membership`, `tracking`, `cancel`, `gift card`, `support hours`, `fee`, `pass`, `damaged`, `spoiled`, `missing`, `order`, `pin code`.
   - **Node 2: `retrieve_and_answer`**: Runs ChromaDB retrieval + generates grounded answer with source doc IDs and confidence score.
   - **Node 3: `direct_answer`**: Returns canned general response `"I can only answer questions about Zepto policies right now."` with empty sources `[]`.

4. **FastAPI REST API (`app.py`)**:
   - `GET /`: Health check endpoint.
   - `POST /ask`: Accepts `AskRequest` (`{"query": str}`) and returns validated `AskResponse` (`{"answer": str, "sources": list, "confidence": float}`).

5. **Containerization (`Dockerfile`)**:
   - Production slim Python container serving FastAPI app via Uvicorn.

## Execution Command

```bash
# Launch FastAPI server locally
python support_assistant/app.py
```
