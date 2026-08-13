# Production Dockerfile for Zepto Grounded GenAI Support Assistant
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy repository code
COPY . .

# Expose FastAPI default port
EXPOSE 7860

# Environment defaults
ENV MOCK_LLM=1
ENV PYTHONPATH=/app

# Command to serve FastAPI REST service locally
CMD ["uvicorn", "support_assistant.app:app", "--host", "0.0.0.0", "--port", "7860"]
