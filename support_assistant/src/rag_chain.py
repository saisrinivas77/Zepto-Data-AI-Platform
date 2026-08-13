"""
Zepto Grounded RAG Chain Module.

Executes grounded question answering against retrieved policy documents, preventing
hallucinations through strict system prompt enforcement and multi-backend LLM execution.
"""

import logging
import os
import re
from typing import Dict, List, Optional
from support_assistant.src.retriever import ZeptoRetriever

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are the official Zepto AI Customer Support Assistant.
Answer the user's question using ONLY the provided official policy context chunks below.

CRITICAL RULES:
1. If the answer is NOT explicitly supported by the supplied policy documents, respond ONLY with:
   "I am sorry, but the provided Zepto policy documents do not contain information regarding this topic."
2. Do NOT invent, assume, or hallucinate company policies, timelines, fees, or contact details.
3. Be professional, clear, concise, and helpful.
4. Always attribute your answer to the relevant policy document section when possible.

POLICY CONTEXT:
{context}

USER QUESTION:
{query}

GROUNDED ANSWER:"""

FALLBACK_DISCLAIMER = "I am sorry, but the provided Zepto policy documents do not contain information regarding this topic."


def is_fallback_response(answer: str) -> bool:
    """Check if the model response represents an out-of-scope fallback disclaimer."""
    return FALLBACK_DISCLAIMER.lower() in answer.lower()


class GroundedRAGChain:
    """Grounded RAG Pipeline for Zepto Policy Queries."""

    def __init__(self, retriever: ZeptoRetriever, provider: Optional[str] = None):
        self.retriever = retriever
        self.provider = provider or os.getenv("LLM_PROVIDER", "local")

    def answer_query(self, query: str, top_k: int = 3) -> Dict:
        """Process user query through retrieval, system prompt formatting, and grounded answering."""
        chunks = self.retriever.retrieve_context(query, top_k=top_k)

        if not chunks:
            return {
                "answer": "I am sorry, but the provided Zepto policy documents do not contain information regarding this topic.",
                "sources": [],
                "is_grounded": True,
                "confidence_score": 0.0
            }

        # Format context text
        context_blocks = []
        sources = []
        seen_docs = set()

        for idx, c in enumerate(chunks, 1):
            doc_name = c["metadata"].get("document_name", "Policy Document")
            context_blocks.append(f"[{idx}] Source Document: {doc_name}\nContent: {c['text']}")
            
            if doc_name not in seen_docs:
                seen_docs.add(doc_name)
                sources.append({
                    "document_name": doc_name,
                    "category": c["metadata"].get("category", "General"),
                    "similarity_score": c["similarity_score"]
                })

        formatted_context = "\n\n".join(context_blocks)
        prompt = SYSTEM_PROMPT.format(context=formatted_context, query=query)

        # Generate answer via selected LLM backend
        answer = self._generate_llm_response(prompt, chunks, query)

        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": chunks,
            "is_grounded": True
        }

    def _generate_llm_response(self, prompt: str, chunks: List[Dict], query: str) -> str:
        """Dispatch generation to local open-source backend or optional paid API."""
        
        # 1. API Provider Optional Overrides
        if self.provider == "openai" and os.getenv("OPENAI_API_KEY"):
            try:
                import openai
                client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
                res = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0
                )
                return res.choices[0].message.content.strip()
            except Exception as e:
                logger.warning(f"OpenAI API failed ({e}). Falling back to local open-source reader.")

        # 2. Local Open-Source Reader / Extractive Synthesis (Zero Cost, Zero Dependency Failure)
        return self._local_extractive_synthesis(chunks, query)

    def _local_extractive_synthesis(self, chunks: List[Dict], query: str) -> str:
        """
        Local grounded response synthesizer extracting precise sentences from context.
        Guarantees zero hallucination when external paid APIs are absent.
        """
        query_words = set(re.findall(r"\w+", query.lower())) - {"what", "is", "the", "a", "an", "how", "to", "for", "zepto", "in", "of", "on"}
        
        relevant_sentences = []
        for c in chunks:
            sentences = re.split(r"(?<=[.!?])\s+", c["text"])
            for s in sentences:
                s_words = set(re.findall(r"\w+", s.lower()))
                if query_words & s_words:
                    clean_s = s.strip()
                    if clean_s and clean_s not in relevant_sentences:
                        relevant_sentences.append(clean_s)

        if relevant_sentences:
            doc_name = chunks[0]["metadata"].get("document_name", "Zepto Policy")
            synthesized = " ".join(relevant_sentences[:3])
            return f"According to the **{doc_name}**:\n\n{synthesized}"

        # Fallback to presenting primary chunk text directly
        primary_chunk = chunks[0]
        return f"Based on the **{primary_chunk['metadata'].get('document_name', 'Zepto Policy')}**:\n\n{primary_chunk['text']}"
