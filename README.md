# RAG QnA Chatbot API
> A production-ready Retrieval-Augmented Generation chatbot API built with FastAPI, Vertex AI, and BigQuery.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)
![Google Cloud](https://img.shields.io/badge/Google_Cloud-Vertex_AI_%7C_BigQuery-4285F4.svg)

## Overview
This API provides a complete end-to-end pipeline for ingesting documents (PDF, DOCX, TXT) and asking context-aware questions using Retrieval-Augmented Generation (RAG). It handles document parsing, chunking, embedding generation using various LLM providers (Google, OpenAI, Anthropic), and stores vectors in Google BigQuery for efficient similarity search.

## Table of Contents
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Endpoints](#api-endpoints)
- [Key Design Decisions](#key-design-decisions)

## Architecture
The pipeline is divided into two main flows:
1. **Ingestion Flow:** `User → POST /upload → Parse → Chunk (Token-based) → Embed (Vertex/OpenAI) → Store (BigQuery)`
2. **Query Flow:** `User → POST /query → Embed Query → BigQuery VECTOR_SEARCH → Return Top-K Chunks`

## Tech Stack

| Component | Technology |
|---|---|
| **API Framework** | FastAPI |
| **Embeddings** | Vertex AI (`text-embedding-004`), OpenAI (`text-embedding-3-small/large`) |
| **Vector Database** | Google BigQuery (`VECTOR_SEARCH`) |
| **File Storage** | Google Cloud Storage (GCS) |
| **Parsing** | PyMuPDF (PDFs), python-docx (DOCX), Document AI (Complex PDFs) |

## Project Structure
```text
QnA-Chatbot-Learning/
├── config/                  # Configuration files and allowlists
├── docs/                    # Project documentation and assets
├── scripts/                 # Setup scripts (e.g., BigQuery schema initialization)
├── src/
│   ├── domain/              # Pydantic models (Entities, Requests, Responses)
│   ├── infrastructure/      # External integrations (BigQuery, GCS, Vertex AI, OpenAI)
│   ├── interfaces/          # Abstract Base Classes (Contracts)
│   └── services/            # Core business logic (Ingestion, Querying, Chunking, Parsing)
├── main.py                  # FastAPI application entry point
├── requirements.txt         # Python dependencies
└── .env                     # Environment variables
```

## Getting Started

### Prerequisites
- Python 3.10+
- Google Cloud Project with BigQuery and Vertex AI enabled
- Google Cloud Storage bucket
- (Optional) OpenAI API Key

### Installation
1. Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

2. Authenticate with Google Cloud:
```bash
gcloud auth application-default login
```

3. Configure your `.env` file (see `.env.example` or use the following keys):
```ini
PROJECT_ID=your-gcp-project-id
REGION=your-gcp-region
BUCKET_NAME=your-gcs-bucket-name
DATASET_ID=rag_chatbot
OPENAI_API_KEY=your-openai-key  # Optional
```

4. Run the application:
```bash
uvicorn main:app --reload
```

## API Endpoints

The API provides the following endpoints for session management, document ingestion, and context retrieval.

![Swagger API Endpoints](swagger%20ui%20screenshot.png)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/session_id` | Generate a fresh, unique Session ID for tracking |
| `POST` | `/upload` | Upload and index documents (supports parallel processing) |
| `GET` | `/status/{session_id}` | Check the ingestion status of a session |
| `GET` | `/health` | Application health check |
| `POST` | `/query` | Query for relevant document chunks using vector search |
| `GET` | `/session/{session_id}/history` | Get the conversation history for a session |

## Key Design Decisions
- **Token-Based Chunking**: Uses a sliding window of 1024 tokens with a 10% overlap to ensure semantic context is maintained without splitting words abruptly.
- **Similarity Thresholding**: Queries enforce a 0.7 cosine similarity threshold. If no chunks meet this threshold, a `low_confidence: true` flag is returned alongside the top-K chunks to signal low relevance.
- **Multi-Provider Support**: Pluggable architecture supports both Google Vertex AI and OpenAI embeddings, routed seamlessly via the `service_provider` parameter.
- **Stateless API & Session Tracking**: The API uses client-provided or generated `session_id`s to group uploaded files and track context across interactions.

## License
MIT License
