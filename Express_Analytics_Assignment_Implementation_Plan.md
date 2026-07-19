# Express Analytics AI/ML Engineer Intern Assignment

## Detailed Implementation Plan

> Based on the assignment requirements.

## 1. Objective

Build a **Retrieval-Augmented Generation (RAG)** application using
**LangGraph** and **FastAPI** that answers questions using a small
technical documentation corpus.

The application must: - Ingest technical documents - Create embeddings -
Store embeddings in a vector database - Retrieve relevant chunks - Grade
retrieved chunks - Retry retrieval if necessary - Generate cited
answers - Expose everything through a FastAPI API

------------------------------------------------------------------------

# 2. Suggested Technology Stack

  Component    Choice
  ------------ ----------------------------------------
  Python       3.11+
  LLM          Gemini 2.5 Flash or Groq Llama
  Framework    LangChain + LangGraph
  Vector DB    ChromaDB
  Embeddings   sentence-transformers/all-MiniLM-L6-v2
  Backend      FastAPI
  Validation   Pydantic
  Server       Uvicorn

------------------------------------------------------------------------

# 3. Project Structure

``` text
rag-doc-assistant/
│
├── app/
│   ├── api/
│   ├── graph/
│   ├── ingestion/
│   ├── retriever/
│   ├── llm/
│   ├── models/
│   ├── utils/
│   └── main.py
│
├── docs/
├── chroma_db/
├── scripts/
│   └── ingest.py
├── tests/
├── README.md
├── requirements.txt
└── .env
```

------------------------------------------------------------------------

# 4. Functional Flow

``` text
User Question
      │
      ▼
Query Analysis
      │
      ▼
Vector Retrieval
      │
      ▼
Document Grading
 ┌────┴────┐
 │         │
Relevant?  No
 │         │
 ▼         ▼
Generate  Rewrite Query
Answer        │
 │            ▼
 └────Retry Retrieval────┘
```

------------------------------------------------------------------------

# 5. Document Corpus

Choose one documentation source (recommended: FastAPI).

Use 3--5 documents.

Store originals inside `docs/`.

------------------------------------------------------------------------

# 6. Ingestion Pipeline

## Step 1

Load markdown/text/html files.

## Step 2

Split into chunks.

Suggested: - Chunk size: 800--1000 characters - Overlap: 150--200
characters

## Step 3

Generate embeddings.

## Step 4

Store in ChromaDB.

Each chunk should include metadata:

``` json
{
  "source":"fastapi-routing.md",
  "chunk_id":14,
  "title":"Routing"
}
```

------------------------------------------------------------------------

# 7. LangGraph State

Suggested state:

``` python
{
 question,
 rewritten_question,
 retrieved_docs,
 relevant_docs,
 answer,
 retries
}
```

Track retries (max 2).

------------------------------------------------------------------------

# 8. Node Details

## Node 1 --- Query Analysis

Input: - Raw question

Tasks: - Rewrite question - Expand keywords - (Optional) classify
question type

Output: - Improved query

------------------------------------------------------------------------

## Node 2 --- Retrieval

Input: - Improved query

Tasks: - Similarity search - Return Top-K chunks - Include metadata

Recommended K = 5

------------------------------------------------------------------------

## Node 3 --- Document Grading

Use LLM.

For each chunk:

Return: - Relevant - Irrelevant

If all irrelevant: - Retry (rewrite + retrieve)

Else: - Keep only relevant chunks.

------------------------------------------------------------------------

## Node 4 --- Generation

Prompt should instruct the LLM to: - Use only retrieved context - Never
invent facts - Mention source citations - Say "I don't know" if context
is insufficient

------------------------------------------------------------------------

# 9. Conditional Routing

If relevant docs: → Generation

Else: → Rewrite Query

Retry limit: 2

After retry limit: Return graceful failure.

------------------------------------------------------------------------

# 10. FastAPI Endpoints

## POST /query

Input

``` json
{
 "question":"..."
}
```

Returns answer + citations.

------------------------------------------------------------------------

## POST /ingest

Accept: - Files or - URLs

Runs ingestion.

------------------------------------------------------------------------

## GET /documents

Returns indexed documents.

------------------------------------------------------------------------

## POST /feedback

Input

``` json
{
 "rating":"up",
 "comment":"Helpful"
}
```

------------------------------------------------------------------------

# 11. Error Handling

Handle: - Empty question - Unsupported files - Missing API key - Empty
vector DB - Retrieval failure - LLM timeout

Return meaningful HTTP status codes.

------------------------------------------------------------------------

# 12. Testing Checklist

-   Ingestion works
-   Chunks stored
-   Retrieval returns relevant chunks
-   Query rewrite works
-   Retry logic works
-   Citations included
-   API endpoints functional

------------------------------------------------------------------------

# 13. README Contents

-   Project overview
-   Architecture
-   Installation
-   Environment variables
-   Running locally
-   API examples
-   Design decisions
-   Chunking strategy
-   Trade-offs
-   Future improvements

------------------------------------------------------------------------

# 14. Suggested Development Order

1.  Create project structure
2.  Setup FastAPI
3.  Implement ingestion
4.  Build vector database
5.  Test retrieval
6.  Integrate LLM
7.  Build LangGraph workflow
8.  Add conditional edges
9.  Build API endpoints
10. Write README
11. Test everything
12. Push to GitHub

------------------------------------------------------------------------

# 15. Nice-to-Have (Bonus)

-   Hallucination checker node
-   Web search fallback
-   Session memory
-   Streamlit UI

------------------------------------------------------------------------

# 16. Evaluation Focus

The assignment strongly emphasizes: - Clean LangGraph workflow - State
management - Conditional routing - Document grading - RAG correctness -
Clear project organization - Good documentation

Feature completeness is less important than a well-reasoned
architecture.
