"""
Zepto Grounded GenAI Support Assistant FastAPI Application (/support_assistant).

Provides POST /ask REST API endpoint serving validated Pydantic JSON responses
orchestrated by the 3-node LangGraph StateGraph flow.
"""

import logging
import os
import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Add module path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from support_assistant.src.schema import AskRequest, AskResponse
from support_assistant.src.graph import ZeptoSupportGraph

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FastAPIApp")

app = FastAPI(
    title="Zepto Grounded GenAI Support Assistant API",
    description="Production-grade LangGraph & ChromaDB RAG API for Zepto policy support automation.",
    version="2.0.0"
)

# Enable CORS for web UI access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global graph instance
graph_engine = ZeptoSupportGraph()


@app.get("/")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "Zepto Grounded GenAI Support Assistant",
        "mock_llm_mode": os.getenv("MOCK_LLM", "1") != "0"
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """
    POST /ask endpoint:
    Accepts Pydantic request model {"query": str} and returns validated Pydantic response model.
    """
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")

    try:
        logger.info(f"Received API query: '{request.query}'")
        response_dict = graph_engine.run(query=request.query)
        return AskResponse(**response_dict)
    except Exception as e:
        logger.error(f"Error processing query '{request.query}': {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("support_assistant.app:app", host="0.0.0.0", port=7860, reload=True)
