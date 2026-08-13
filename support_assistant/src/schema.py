"""
Zepto Support Assistant Pydantic Schemas (/support_assistant).

Defines structured request and response models for FastAPI endpoints and RAG output validation.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Pydantic model for incoming query requests."""
    query: str = Field(..., description="User query string", json_schema_extra={"example": "What is Zepto's policy regarding damaged items upon delivery?"})


class AskResponse(BaseModel):
    """Pydantic model for validated structured assistant responses."""
    answer: str = Field(..., description="Generated answer text or grounded context snippet")
    sources: List[str] = Field(default_factory=list, description="List of source document IDs used")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")


class StructuredPromptTemplate:
    """
    Structured Prompt Template following role-context-task-format-length skeleton,
    including negative constraints and a few-shot example for MOCK_LLM=0 mode.
    """
    ROLE = "You are the official Zepto AI Customer Support Assistant."
    CONTEXT = "Official Zepto policy document chunks retrieved from ChromaDB: {context}"
    TASK = "Answer the user's question using ONLY the provided official policy context."
    FORMAT = "Return output adhering strictly to JSON: {{'answer': str, 'sources': list, 'confidence': float}}"
    LENGTH = "Be concise, helpful, and under 3 sentences."
    NEGATIVE_CONSTRAINT = "Do NOT invent, assume, or answer using information not present in the provided context."
    FEW_SHOT_EXAMPLE = (
        "Example:\n"
        "Context: 'Standard delivery is free on orders over INR 149.'\n"
        "Query: 'What is the minimum order for free delivery?'\n"
        "Answer: 'Standard delivery is free for orders exceeding INR 149.'"
    )

    @classmethod
    def format_prompt(cls, query: str, context: str) -> str:
        return (
            f"ROLE: {cls.ROLE}\n"
            f"CONTEXT: {cls.CONTEXT.format(context=context)}\n"
            f"TASK: {cls.TASK}\n"
            f"FORMAT: {cls.FORMAT}\n"
            f"LENGTH: {cls.LENGTH}\n"
            f"NEGATIVE CONSTRAINT: {cls.NEGATIVE_CONSTRAINT}\n\n"
            f"{cls.FEW_SHOT_EXAMPLE}\n\n"
            f"USER QUERY: {query}\n"
            f"GROUNDED RESPONSE:"
        )
