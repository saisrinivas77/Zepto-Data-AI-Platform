"""
Zepto Support Assistant - Streamlit Web Application.

Interactive user interface for querying Zepto policy documents via Grounded RAG.
"""

import sys
import os
from pathlib import Path
import streamlit as st

# Add root directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from support_assistant.src.document_loader import load_policy_documents
from support_assistant.src.chunker import chunk_all_documents
from support_assistant.src.embeddings import ZeptoEmbeddingModel
from support_assistant.src.vector_store import ZeptoVectorStore
from support_assistant.src.retriever import ZeptoRetriever
from support_assistant.src.rag_chain import GroundedRAGChain

# Configure Streamlit page layout
st.set_page_config(
    page_title="Zepto AI Support Assistant",
    page_icon="⚡",
    layout="wide"
)


@st.cache_resource
def initialize_rag_system():
    """Initialize document loading, vector indexing, and RAG chain once at startup."""
    docs = load_policy_documents()
    chunks = chunk_all_documents(docs)
    
    embedder = ZeptoEmbeddingModel()
    embeddings = embedder.embed_texts([c["text"] for c in chunks])
    
    vector_store = ZeptoVectorStore(embedding_dim=embeddings.shape[1] if len(embeddings) > 0 else 384)
    vector_store.add_chunks(chunks, embeddings)
    
    retriever = ZeptoRetriever(embedder=embedder, vector_store=vector_store, similarity_threshold=0.15)
    rag_chain = GroundedRAGChain(retriever=retriever)
    
    return rag_chain, len(docs), len(chunks)


def main():
    st.title("⚡ Zepto AI Grounded Support Assistant")
    st.markdown("### Official Policy & Customer Support Knowledge Engine")
    st.caption("Ask questions about delivery SLAs, refund policies, cancellations, Zepto Pass, and quality guarantees.")

    # Load RAG system
    with st.spinner("Initializing Zepto Policy Vector Store..."):
        rag_chain, doc_count, chunk_count = initialize_rag_system()

    # Sidebar info
    with st.sidebar:
        st.header("📊 Knowledge Base Info")
        st.metric("Loaded Policy Documents", doc_count)
        st.metric("Indexed Vector Chunks", chunk_count)
        st.divider()
        st.markdown("#### ⚡ Sample Queries")
        
        sample_queries = [
            "What is Zepto's delivery SLA?",
            "How long does a refund take for UPI?",
            "What are the benefits of Zepto Pass?",
            "What is the return window for fresh fruits?",
            "What is the weather on Mars?"
        ]
        
        for q in sample_queries:
            if st.button(q, key=f"btn_{q}"):
                st.session_state["user_query"] = q

    # User Input
    user_query = st.text_input(
        "Enter your customer support question:",
        value=st.session_state.get("user_query", ""),
        placeholder="e.g., How do I cancel my order?",
        key="query_input"
    )

    if st.button("Get Answer", type="primary") or user_query:
        if not user_query.strip():
            st.warning("Please enter a question.")
            return

        with st.spinner("Searching Zepto policy knowledge base..."):
            res = rag_chain.answer_query(user_query)

        st.subheader("💡 Grounded Answer")
        st.markdown(res["answer"])

        # Display Source Document Attribution
        if res["sources"]:
            st.divider()
            st.subheader("📑 Supporting Source Documents")
            for idx, src in enumerate(res["sources"], 1):
                with st.expander(f"Source {idx}: {src['document_name']} ({src['category']})"):
                    st.write(f"**Document Name:** {src['document_name']}")
                    st.write(f"**Category:** {src['category']}")
                    st.write(f"**Similarity Match Score:** `{src['similarity_score']:.4f}`")
                    
                    # Show chunk snippet
                    chunk_snippets = [c["text"] for c in res["retrieved_chunks"] if c["metadata"].get("document_name") == src["document_name"]]
                    if chunk_snippets:
                        st.markdown("**Retrieved Snippet:**")
                        st.info(chunk_snippets[0])
        else:
            st.info("No matching policy documents found in the database for this query.")


if __name__ == "__main__":
    main()
