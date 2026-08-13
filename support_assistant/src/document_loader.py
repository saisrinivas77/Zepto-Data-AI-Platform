"""
Zepto Document Loader Module.

Reads policy markdown files from support_assistant/documents/, extracts YAML frontmatter
metadata (document_name, category, source), and returns structured document objects.
"""

import logging
import os
import re
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)


def parse_frontmatter(content: str) -> Tuple[Dict[str, str], str]:
    """Extract YAML frontmatter header metadata and body text from markdown files."""
    metadata = {}
    body = content

    frontmatter_match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", content, re.DOTALL)
    if frontmatter_match:
        yaml_text = frontmatter_match.group(1)
        body = frontmatter_match.group(2)
        
        for line in yaml_text.split("\n"):
            if ":" in line:
                key, val = line.split(":", 1)
                metadata[key.strip()] = val.strip()

    return metadata, body.strip()


def load_policy_documents(docs_dir: str = "support_assistant/documents/") -> List[Dict]:
    """Load all policy markdown documents from directory."""
    docs_path = Path(docs_dir)
    documents = []

    if not docs_path.exists():
        logger.error(f"Documents directory {docs_dir} does not exist.")
        return documents

    for file_path in docs_path.glob("*.md"):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            metadata, body = parse_frontmatter(content)
            
            # Default fallback metadata
            metadata.setdefault("document_name", file_path.stem.replace("_", " ").title())
            metadata.setdefault("category", "General Policy")
            metadata.setdefault("source", "Zepto Official Policy")
            metadata["file_path"] = str(file_path)

            documents.append({
                "content": body,
                "metadata": metadata
            })
            logger.info(f"Loaded document: {metadata['document_name']} ({len(body)} chars)")
        except Exception as e:
            logger.error(f"Failed to load document {file_path}: {e}")

    logger.info(f"Loaded total of {len(documents)} policy documents.")
    return documents


if __name__ == "__main__":
    from typing import Tuple
    docs = load_policy_documents()
    print(f"Loaded {len(docs)} documents.")
