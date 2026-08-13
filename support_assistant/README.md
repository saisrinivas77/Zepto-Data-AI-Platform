# Zepto Grounded GenAI Support Assistant (`/support_assistant`)

## 📌 Module Overview
The **Grounded GenAI Support Assistant** is Module 3 (25 Marks) of the **Zepto Data & AI Platform Capstone Project**. It implements a Retrieval-Augmented Generation (RAG) assistant that answers customer inquiries exclusively using Zepto's official policy documentation, eliminating hallucinations and providing transparent source attributions.

> **Project Policy**: No screenshots, images, PDFs, slide decks, presentations, video, or audio are required or accepted anywhere in this project. All deliverables, code logic, prompt guardrails, and evaluations are 100% textual.

---

## 🏗️ RAG Architecture

```text
  ┌───────────────────────┐
  │   Zepto Policy Docs   │
  │ (Markdown + Metadata) │
  └───────────┬───────────┘
              │
              ▼
  ┌───────────────────────┐
  │ Frontmatter Parsing & │
  │ Overlapping Chunking  │
  └───────────┬───────────┘
              │
              ▼
  ┌───────────────────────┐
  │ SentenceTransformers  │
  │ (all-MiniLM-L6-v2)    │
  └───────────┬───────────┘
              │
              ▼
  ┌───────────────────────┐
  │ Vector Store Indexing │
  │   (FAISS / Cosine)    │
  └───────────┬───────────┘
              │
              ▼
  ┌───────────────────────┐
  │   Semantic Retriever  │
  │ (Score Thresholding)  │
  └───────────┬───────────┘
              │
              ▼
  ┌───────────────────────┐
  │ Grounded QA Chain &   │
  │ System Prompt Guard   │
  └───────────┬───────────┘
              │
              ▼
  ┌───────────────────────┐
  │     Streamlit UI      │
  │  Answer + Sources     │
  └───────────────────────┘
```

---

## 📂 Directory Structure

```text
support_assistant/
├── README.md                 # Module documentation
├── app.py                    # Streamlit interactive web application UI
├── documents/                # Zepto policy document corpus
│   ├── delivery_policy.md
│   ├── refund_policy.md
│   ├── cancellation_policy.md
│   ├── zepto_pass.md
│   ├── quality_guarantee.md
│   └── customer_support_faq.md
├── src/
│   ├── document_loader.py    # Document & YAML frontmatter parser
│   ├── chunker.py            # Recursive character text splitter with metadata
│   ├── embeddings.py         # SentenceTransformer embedding generator
│   ├── vector_store.py       # FAISS / NumPy cosine similarity vector database
│   ├── retriever.py          # Semantic k-NN retriever with score filter
│   └── rag_chain.py          # Grounded QA engine & system prompt guardrail
└── tests/
    └── test_support_assistant.py  # Pytest unit & integration test suite
```

---

## 🛡️ Anti-Hallucination Guardrails & System Prompt

The RAG engine enforces strict system prompt instructions:
1. **Context-Only Generation**: The LLM must answer queries using ONLY the retrieved context.
2. **Explicit Fallback for Missing Info**: If the question cannot be answered from the retrieved policy documents, the assistant responds with:
   > *"I am sorry, but the provided Zepto policy documents do not contain information regarding this topic."*
3. **Transparent Attribution**: Every valid response links back to the source document name and category.

---

## 💻 Zero-Cost Local Execution

The assistant requires **NO paid API keys**. It uses:
- **Embeddings**: Local open-source `sentence-transformers/all-MiniLM-L6-v2`.
- **Vector Search**: Local `FAISS` or NumPy cosine matrix index.
- **LLM Synthesis**: Local grounded extractive synthesis engine (with optional `.env` overrides for OpenAI/Gemini if API keys are provided).

---

## 🚀 Execution Instructions

Run unit & integration test suite:

```bash
python -m pytest support_assistant/tests/
```

Launch Streamlit Web App:

```bash
streamlit run support_assistant/app.py
```
