<<<<<<< HEAD
# Cost-Efficient RAG Application

Production-quality implementation for Problem 1 of the Gen AI / Applied AI-ML Engineering take-home assignment.

The app ingests PDF files, chunks them, embeds chunks with sentence-transformers, stores vectors in ChromaDB, retrieves relevant context with optional metadata filters, and returns grounded answers with source citations.

## Features

- FastAPI backend
- PDF ingestion with PyPDF
- Recursive chunking with `RecursiveCharacterTextSplitter`
- Configurable `CHUNK_SIZE` and `CHUNK_OVERLAP` from `.env`
- Sentence Transformers embeddings
- Persistent ChromaDB vector store
- Duplicate document and duplicate chunk prevention
- Metadata filtering by `document_id`, `filename`, `page_number`, and `source`
- Top-K retrieval
- Grounded answers with citations
- `"No relevant context found"` when no chunks pass the relevance threshold
- Request, retrieval, latency, chunk count, and token usage logging
- No hardcoded secrets

## Project Structure

```text
app/
  api/            FastAPI routes and dependency wiring
  core/           Settings and logging
  ingestion/      PDF loading, text cleaning, chunking
  retrieval/      Top-K retrieval
  schemas/        API request and response models
  services/       Embeddings, ChromaDB, generation, RAG orchestration
data/
  raw/            Place sample PDF files here
  chroma/         ChromaDB persistence directory
scripts/
  ingest_documents.py
tests/
```

## Setup

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Place PDFs in either `data/` or `data/raw/`. The default `DATA_DIR=./data` searches recursively, so both locations are supported.

## Environment Variables

```env
DATA_DIR=./data
CHUNK_SIZE=800
CHUNK_OVERLAP=120
CHROMA_PERSIST_DIR=./data/chroma
CHROMA_COLLECTION_NAME=rag_documents
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
DEFAULT_TOP_K=5
MIN_RELEVANCE_SCORE=0.35
OPENAI_API_KEY=
GENERATION_MODEL=gpt-4o-mini
MAX_CONTEXT_CHUNKS=5
```

`OPENAI_API_KEY` is optional. If it is not set, the API still returns a grounded extractive answer from retrieved chunks and logs estimated token usage.

## Run Ingestion

Command-line ingestion:

```powershell
python scripts/ingest_documents.py --data-dir data --preview
```

API ingestion:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/api/v1/ingest `
  -ContentType "application/json" `
  -Body '{"data_dir":"data"}'
```

Duplicate detection uses the PDF file content hash as `document_id`, so re-ingesting the same PDF does not create duplicate vectors.

## Run API

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open API docs:

```text
http://localhost:8000/docs
```

## API Endpoints

Health:

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/health
```

Retrieve Top-K chunks:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/api/v1/retrieve `
  -ContentType "application/json" `
  -Body '{"query":"What is this document about?","top_k":5}'
```

Ask a grounded question:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/api/v1/query `
  -ContentType "application/json" `
  -Body '{"question":"What is this document about?","top_k":5}'
```

Ask with metadata filtering:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/api/v1/query `
  -ContentType "application/json" `
  -Body '{"question":"Summarize page 1","top_k":3,"filters":{"filename":"sample.pdf","page_number":1}}'
```

## Why ChromaDB

ChromaDB is lightweight, local-first, persistent, and simple to operate without managed infrastructure. That makes it cost-efficient for a take-home RAG system while still supporting metadata storage, metadata filtering, duplicate-safe IDs, and Top-K similarity search.

It integrates cleanly with sentence-transformers and FastAPI, and it can be swapped later behind the vector store service if the application needs a managed vector database.
=======
# GENAI-ASSIGNMENT
Cost-Efficient RAG Application built with FastAPI, ChromaDB, Sentence Transformers, and OpenAI. Supports PDF ingestion, semantic retrieval, grounded question answering with citations, configurable chunking, and low-cost vector search.
>>>>>>> 5304125bd40b8001681d6ccb61bee7ef859ac697
