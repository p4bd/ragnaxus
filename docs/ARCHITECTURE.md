# Architecture Notes

RAGNexus separates the RAG pipeline into small runtime modules so each provider can be replaced without rewriting the orchestration layer.

## Main Boundaries

- `src/core` owns stable data types, settings, response assembly, query orchestration, and tracing.
- `src/libs` contains external provider adapters and interface implementations.
- `src/ingestion` owns document processing from loader output to vector and sparse index persistence.
- `src/mcp_server` owns MCP protocol registration and stdio-safe server startup.
- `src/observability` owns structured logs, trace readers, evaluation, and dashboard pages.

## Query Path

1. A tool call reaches `query_knowledge_hub`.
2. `QueryProcessor` builds the retrieval plan from settings.
3. Dense and sparse retrievers fetch candidates independently.
4. RRF fusion merges ranked candidates.
5. Optional reranking trims and reorders results.
6. The response builder returns answer text, citations, and trace metadata.

## Ingestion Path

1. Load source documents with a configured loader.
2. Split documents into retrieval-sized chunks.
3. Optionally refine chunks and enrich metadata.
4. Generate embeddings in batches.
5. Upsert chunks into the vector store and update the BM25 index.
6. Persist ingestion traces for dashboard inspection.

## Configuration Policy

`config/settings.yaml` is committed as a safe default configuration. Real credentials should come from environment variables or local untracked files.
