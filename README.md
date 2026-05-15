# RAGNexus

RAGNexus is a modular RAG service that turns local documents into queryable knowledge collections and exposes retrieval tools through the Model Context Protocol (MCP). It combines document ingestion, hybrid retrieval, reranking, multimodal document handling, evaluation, and a Streamlit operations dashboard in one Python codebase.

The project is designed as an engineering-oriented RAG backend: each major capability is isolated behind a small interface, configured from YAML, and covered by focused tests.

## Core Capabilities

| Area | What it does |
| --- | --- |
| Document ingestion | Loads PDF/text documents, chunks content, enriches metadata, generates embeddings, and persists searchable indexes. |
| Hybrid retrieval | Combines dense vector search and sparse BM25 retrieval, then merges candidates with reciprocal rank fusion. |
| Reranking | Supports disabled, cross-encoder, or LLM-based reranking depending on deployment needs. |
| Multimodal RAG | Uses a vision LLM to caption document images and attach image context back into text chunks. |
| MCP server | Exposes `query_knowledge_hub`, `list_collections`, and `get_document_summary` as MCP tools. |
| Observability | Records ingestion/query traces and provides a Streamlit dashboard for inspection. |
| Evaluation | Provides custom retrieval metrics and optional Ragas integration for regression checks. |

## Architecture

```text
documents
   |
   v
Loader -> Splitter -> Transform -> Embedding -> VectorStore + BM25
                                                   |
                                                   v
Query -> Dense Retriever + Sparse Retriever -> RRF Fusion -> Reranker -> Response
                                                   |
                                                   v
                                            MCP Tools / Dashboard
```

The code is organized around runtime boundaries:

- `src/core`: shared types, configuration loading, query orchestration, response assembly, tracing.
- `src/libs`: provider adapters for LLMs, embeddings, splitters, rerankers, evaluators, loaders, and vector stores.
- `src/ingestion`: ingestion pipeline orchestration and storage upsert logic.
- `src/mcp_server`: MCP protocol server and tool registrations.
- `src/observability`: structured logging, evaluation runner, and Streamlit dashboard.
- `scripts`: CLI entry points for ingestion, querying, evaluation, and dashboard startup.
- `tests`: unit, integration, and e2e coverage for the main boundaries.

## Agent Workflow

RAGNexus is built to act as a knowledge tool provider for agent systems:

1. An MCP client starts the server over stdio.
2. The client calls `list_collections` to inspect available indexes.
3. The client calls `query_knowledge_hub` with a natural-language question and optional collection filters.
4. The query engine retrieves dense and sparse candidates, fuses rankings, optionally reranks, and builds a cited response payload.
5. The client can call `get_document_summary` for collection-level context before planning follow-up actions.

This keeps agent logic outside the RAG backend while giving agents a stable tool contract.

## Tech Stack

- Python 3.10+
- MCP Python SDK
- ChromaDB for vector persistence
- BM25 sparse index with `jieba` tokenization support
- MarkItDown for document parsing
- Streamlit dashboard
- Ragas / custom metrics for evaluation
- Pytest, Ruff, Mypy for local quality checks

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

Review `config/settings.yaml`, then run:

```bash
python scripts/ingest.py --path examples/documents --collection demo
python scripts/query.py --query "What documents are available?" --collection demo
```

Start the dashboard:

```bash
python scripts/start_dashboard.py
```

Run the MCP server:

```bash
python main.py
```

## Configuration

The public `config/settings.yaml` is safe to commit. It contains no credentials and defaults to local Ollama-style endpoints where possible.

Recommended credential handling:

```bash
copy .env.example .env
```

Then set provider credentials in your shell or process manager:

- `OPENAI_API_KEY`
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_VERSION`
- `DEEPSEEK_API_KEY`
- `OLLAMA_BASE_URL`

Provider-specific fields can also be placed in `config/settings.yaml` for local development, but avoid committing real keys.

## Usage Examples

Ingest a folder:

```bash
python scripts/ingest.py --path ./examples/documents --collection research_notes
```

Query a collection:

```bash
python scripts/query.py --query "Summarize the retrieval pipeline" --collection research_notes
```

Run focused tests:

```bash
pytest tests/unit
```

Run linting:

```bash
ruff check src scripts tests
```

## Repository Hygiene

Runtime data is intentionally excluded from Git:

- `data/`
- `logs/`
- `.env`
- cache directories
- IDE metadata

The project can recreate runtime indexes by rerunning ingestion against source documents.

## Roadmap

- Add Docker and Compose profiles for local MCP + dashboard deployment.
- Add a small benchmark dataset for reproducible retrieval evaluation.
- Add CI jobs for unit tests, linting, and package build checks.
- Improve dashboard controls for collection lifecycle management.
- Add optional Qdrant support behind the existing vector store interface.
