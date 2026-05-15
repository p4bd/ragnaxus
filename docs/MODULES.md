# Module Guide

## Runtime

- `main.py`: compatibility entry point for the MCP server.
- `src/mcp_server`: server bootstrap and MCP tool registration.
- `src/core/query_engine`: retrieval orchestration and fusion.
- `src/core/response`: response payload and citation assembly.

## Ingestion

- `src/libs/loader`: document parsing adapters.
- `src/libs/splitter`: chunking strategy adapters.
- `src/ingestion/transform`: optional chunk refinement, metadata enrichment, and image captioning.
- `src/ingestion/storage`: vector and sparse index write path.

## Operations

- `src/observability/logger.py`: shared logger setup and JSONL trace writer.
- `src/observability/dashboard`: Streamlit pages and data services.
- `src/observability/evaluation`: custom and Ragas evaluation runners.
