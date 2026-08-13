"""
Zepto Document Chunker Module.

Splits policy documents into semantically coherent text chunks while preserving
source metadata and document hierarchy context.
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def chunk_document(
    doc: Dict,
    chunk_size: int = 400,
    chunk_overlap: int = 60
) -> List[Dict]:
    """Split a single document into overlapping text chunks."""
    content = doc["content"]
    metadata = doc["metadata"]
    chunks = []

    # Split by section headers or double newlines first
    paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
    
    current_chunk = ""
    chunk_idx = 0

    for p in paragraphs:
        if len(current_chunk) + len(p) + 2 <= chunk_size:
            current_chunk = f"{current_chunk}\n\n{p}".strip()
        else:
            if current_chunk:
                chunks.append({
                    "chunk_id": f"{metadata['document_name'].replace(' ', '_')}_{chunk_idx}",
                    "text": current_chunk,
                    "metadata": metadata.copy()
                })
                chunk_idx += 1
            
            # Start new chunk with overlap
            if len(p) > chunk_size:
                # Sub-chunk long paragraph by sentences/lines
                for i in range(0, len(p), chunk_size - chunk_overlap):
                    sub_text = p[i:i + chunk_size]
                    chunks.append({
                        "chunk_id": f"{metadata['document_name'].replace(' ', '_')}_{chunk_idx}",
                        "text": sub_text,
                        "metadata": metadata.copy()
                    })
                    chunk_idx += 1
                current_chunk = ""
            else:
                current_chunk = p

    if current_chunk:
        chunks.append({
            "chunk_id": f"{metadata['document_name'].replace(' ', '_')}_{chunk_idx}",
            "text": current_chunk,
            "metadata": metadata.copy()
        })

    return chunks


def chunk_all_documents(
    documents: List[Dict],
    chunk_size: int = 400,
    chunk_overlap: int = 60
) -> List[Dict]:
    """Process a list of documents into chunk objects."""
    all_chunks = []
    for doc in documents:
        doc_chunks = chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        all_chunks.extend(doc_chunks)

    logger.info(f"Chunked {len(documents)} documents into {len(all_chunks)} total chunks.")
    return all_chunks
