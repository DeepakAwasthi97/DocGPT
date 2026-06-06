# private-doc-rag

## Problem Statement

Organizations often have large volumes of proprietary documents stored in PDFs, Word files, spreadsheets, and presentations. These assets contain mission-critical knowledge, but they are difficult to query and reason over without exposing sensitive data to third-party search engines or external web services.

This project builds an on-premises Retrieval-Augmented Generation (RAG) system using Docling for document conversion and a generic LLM API for language understanding. The system is designed to ingest proprietary documents, create a local searchable knowledge base, and answer queries only from the supplied documents.

## Solution Overview

The system is implemented as a modular pipeline:

1. **Document Processor**
   - Converts PDF, DOCX, PPTX, XLSX, and other supported document types into structured machine-readable text.
   - Uses Docling when available to preserve document hierarchy and section structure.
   - Splits content into retrieval-friendly chunks.

2. **Hybrid Retriever**
   - Stores vector embeddings locally in a persistent vector database.
   - Builds a BM25 index for additional lexical relevance.
   - Combines semantic search and keyword search for more reliable retrieval.

3. **Research Agent**
   - Uses the configured LLM provider to generate an answer from verified context.
   - Explicitly refuses to answer if the documents do not support the question.

4. **Verification Agent**
   - Validates the generated answer against the original sources.
   - Flags unsupported claims and contradictions.

## Repository Layout

```
private-doc-rag/
├── documents/               # User drops proprietary files here
├── db/                      # Persistent local vector database storage
├── src/
│   ├── __init__.py
│   ├── ingester.py          # Docling parsing & vector embedding logic
│   └── app.py               # Streamlit app and pipeline orchestration
├── .env.example             # Template for API keys, URLs, and model names
├── README.md                # Documentation on how to install and run
├── requirements.txt         # Python dependencies
└── docker-compose.yml       # Optional local deployment helper
```

## Getting Started

1. Copy `.env.example` to `.env` and provide your Qwen API values.

2. Place your proprietary documents in `documents/`.

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit app:

```bash
streamlit run src/app.py
```

### Provider configuration

The system is provider-agnostic: any service that supports OpenAI-style `/v1/chat/completions` and `/v1/embeddings` endpoints should work.

Use environment variables in `.env` like:

```env
API_URL=https://api.openrouter.ai
API_KEY=your_openrouter_api_key
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

Then run the app the same way.

## Usage

- Click **Ingest documents from /documents** to build the local index.
- Enter a question in the text area.
- Click **Search and answer**.
- The system will return an answer and list the supporting sources.

## Security and On-Premises Design

- All proprietary documents remain inside the local `documents/` directory.
- Semantic embeddings and indexes are stored locally under `db/`.
- The LLM interaction is limited to the organization-provided API.
- No external web search is performed.
