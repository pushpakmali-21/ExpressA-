# Express Analytics AI/ML Engineer Intern Assignment

# Master Implementation Blueprint

> This document is a complete project blueprint based on the assignment
> PDF. It is intended to be followed from start to finish.

------------------------------------------------------------------------

# Table of Contents

1.  Assignment Requirements Breakdown
2.  Success Criteria
3.  High-Level Architecture
4.  Repository Structure
5.  Development Roadmap
6.  Technology Stack
7.  Data Flow
8.  Document Corpus Strategy
9.  Ingestion Pipeline
10. Embeddings
11. Vector Database
12. LangGraph State Design
13. Node-by-Node Design
14. Conditional Routing
15. Prompt Design
16. FastAPI API Design
17. Folder Responsibilities
18. Testing Plan
19. README Checklist
20. GitHub Submission Checklist
21. Common Mistakes
22. Stretch Goals
23. Suggested Timeline

------------------------------------------------------------------------

# 1. Assignment Requirements Breakdown

The assignment asks you to build a **technical documentation
assistant**.

A user asks a question.

Your system should: - understand the question - retrieve relevant
documentation - verify whether retrieved documents are actually
relevant - retry if retrieval fails - generate an answer only from
retrieved context - include citations - expose everything using FastAPI

The core evaluation is **reasoning and architecture**, not the number of
features.

------------------------------------------------------------------------

# 2. Success Criteria

Minimum deliverables:

-   Working RAG pipeline
-   LangGraph StateGraph
-   Query rewriting
-   Retrieval
-   Document grading
-   Conditional routing
-   Answer generation
-   FastAPI
-   GitHub repository
-   README

------------------------------------------------------------------------

# 3. High-Level Architecture

``` text
User
 │
 ▼
POST /query
 │
 ▼
LangGraph

Query Analysis
      │
      ▼
Retriever
      │
      ▼
Document Grader
      │
 ┌────┴────┐
 │         │
Yes        No
 │         │
 ▼         ▼
Generator Rewrite Query
 │         │
 ▼         ▼
Answer   Retry
```

------------------------------------------------------------------------

# 4. Suggested Repository Structure

``` text
rag-assistant/

app/
    api/
    graph/
    ingestion/
    retriever/
    prompts/
    llm/
    vectorstore/
    services/
    schemas/
    config.py
    main.py

docs/
scripts/
tests/
README.md
requirements.txt
.env.example
```

Each folder should have only one responsibility.

------------------------------------------------------------------------

# 5. Development Order

Phase 1 - Setup project - Install dependencies

Phase 2 - Load documents

Phase 3 - Chunk documents

Phase 4 - Create embeddings

Phase 5 - Store vectors

Phase 6 - Test retrieval

Phase 7 - Build LangGraph

Phase 8 - Build FastAPI

Phase 9 - Documentation

------------------------------------------------------------------------

# 6. Recommended Stack

Python 3.11

FastAPI

LangChain

LangGraph

ChromaDB

sentence-transformers

Gemini Flash (or Groq)

Pydantic

Uvicorn

------------------------------------------------------------------------

# 7. Data Flow

Question

↓

Rewrite

↓

Embedding Search

↓

Top 5 Chunks

↓

Grade Chunks

↓

Filter

↓

Generate

↓

Return Answer

------------------------------------------------------------------------

# 8. Document Corpus

Use one documentation set only.

Recommendation:

FastAPI documentation

Possible pages:

-   Routing
-   Request Body
-   File Upload
-   Dependencies
-   Middleware

Advantages: - Clean - Consistent - Easy citations

------------------------------------------------------------------------

# 9. Ingestion Pipeline

## Step 1

Load documents.

Supported: - Markdown - HTML - TXT

## Step 2

Clean text.

Remove: - Navigation - Headers - Footer noise

## Step 3

Chunking

Suggested:

Chunk size: 900 characters

Overlap: 150 characters

Reason: Preserves context while avoiding oversized chunks.

## Step 4

Embeddings

Generate embedding per chunk.

## Step 5

Store

Metadata example

source page title chunk_id

------------------------------------------------------------------------

# 10. Embedding Strategy

Recommended model

all-MiniLM-L6-v2

Advantages

-   Free
-   Fast
-   Good retrieval quality

------------------------------------------------------------------------

# 11. Vector Database

Recommended

ChromaDB

Collections

technical_docs

Each record

Document

Embedding

Metadata

------------------------------------------------------------------------

# 12. LangGraph State

Suggested state fields

question

rewritten_question

retrieved_documents

relevant_documents

generated_answer

retry_count

sources

classification

------------------------------------------------------------------------

# 13. Node Design

## Node 1

Query Analysis

Input

User question

Output

Improved query

Responsibilities

Expand keywords

Fix ambiguity

Optional classification

------------------------------------------------------------------------

## Node 2

Retriever

Input

Improved query

Output

Top K chunks

Responsibilities

Similarity search

Metadata collection

------------------------------------------------------------------------

## Node 3

Document Grader

Purpose

Remove irrelevant chunks.

Prompt idea

"Determine whether this document helps answer the user's question."

Output

Relevant

Irrelevant

If zero relevant

Return RETRY

------------------------------------------------------------------------

## Node 4

Generator

Context

Relevant chunks only

Prompt rules

Never hallucinate.

Use only supplied context.

Always cite source names.

If unsure

Return

"I don't know based on the provided documentation."

------------------------------------------------------------------------

# 14. Conditional Routing

Pseudo flow

IF relevant docs

Generate

ELSE

Rewrite

Retry

IF retry \>2

Return failure response

------------------------------------------------------------------------

# 15. Prompt Engineering

Prompt 1

Rewrite query

Prompt 2

Grade document

Prompt 3

Generate answer

Keep prompts modular inside prompts/ folder.

------------------------------------------------------------------------

# 16. FastAPI

POST /query

Accepts question

Returns

answer

sources

POST /ingest

Uploads documents

GET /documents

Lists indexed files

POST /feedback

Thumbs up/down

Comment

------------------------------------------------------------------------

# 17. Validation

Reject

Empty question

Missing files

Invalid URLs

Handle

Missing API keys

Vector DB unavailable

LLM timeout

------------------------------------------------------------------------

# 18. Logging

Log

Queries

Retries

Retrieval count

Generation latency

Errors

------------------------------------------------------------------------

# 19. Testing

Unit tests

Retriever

Chunker

Grader

Generator

API tests

Endpoint responses

Integration test

End-to-end query

------------------------------------------------------------------------

# 20. README

Include

Architecture diagram

Setup

Environment variables

Installation

Run instructions

API examples

Screenshots

Trade-offs

Future work

------------------------------------------------------------------------

# 21. Common Mistakes

Do not:

Use whole documents instead of chunks

Skip citations

Skip retry logic

Mix node responsibilities

Hardcode API keys

Ignore metadata

------------------------------------------------------------------------

# 22. Bonus

Conversation memory

Hallucination checker

Web search fallback

Streamlit UI

Docker

------------------------------------------------------------------------

# 23. Two-Day Schedule

## Day 1

Environment

Ingestion

Embeddings

Vector DB

Retriever

LangGraph skeleton

## Day 2

Generation

FastAPI

Testing

README

GitHub cleanup

Final demo

------------------------------------------------------------------------

# Final Advice

Prioritize correctness over complexity.

A clean, well-documented implementation that satisfies every mandatory
requirement is likely to score higher than a feature-heavy project with
weak architecture.
