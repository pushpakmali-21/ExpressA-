# Express Analytics RAG Assistant

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0-green)
![LangGraph](https://img.shields.io/badge/LangGraph-0.0.30-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4.24-purple)

A production-grade Retrieval-Augmented Generation (RAG) API built for technical documentation.

## Overview
This system uses **Self-Reflective RAG**. Instead of blindly passing documents to an LLM, a LangGraph orchestrator:
1. Rewrites user queries for optimal semantic search.
2. Retrieves relevant chunks from a local ChromaDB vector store.
3. Grades the chunks for relevance.
4. Recursively retries the search if chunks are irrelevant.
5. Generates an answer strictly grounded in the technical documentation, complete with citations.

## Architecture
The system is built on a modern micro-service architecture:
- **FastAPI Layer**: Asynchronous routing and Pydantic validation.
- **Orchestration Layer**: LangGraph state machine.
- **Data Layer**: ChromaDB + `sentence-transformers/all-MiniLM-L6-v2`.

## Installation

1. Clone the repository and setup a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Setup environment variables:
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

## Running the Application

1. **Ingest Documentation:**
Add your markdown files to `data/raw_docs/`. A sample `fastapi_routing.md` is provided.
Run the ingestion script to chunk, embed, and store them:
```bash
python scripts/run_ingestion.py
```

2. **Start the API:**
```bash
uvicorn app.main:app --reload
```

3. **Explore the Docs:**
Navigate to `http://127.0.0.1:8000/docs` to see the auto-generated Swagger UI and interact with the API endpoints.

## Example API Request
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/api/v1/query' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "question": "How do I create path parameters in FastAPI?"
}'
```

## Testing
Run unit tests with Pytest:
```bash
pytest tests/
```

## Design Decisions
- **LangGraph over LangChain:** We chose LangGraph to enable cyclical routing (retry logic based on document grading) which is extremely difficult in standard linear LangChain chains.
- **ChromaDB + all-MiniLM-L6-v2:** Chosen for lightning-fast local execution without relying on paid embedding APIs.
- **Chunk Size (900):** Optimized to fit roughly 150-250 tokens per chunk, ideal for capturing full paragraphs while maintaining dense semantic meaning.
