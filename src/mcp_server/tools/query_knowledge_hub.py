"""MCP Tool: query_knowledge_hub

This tool provides knowledge retrieval capabilities through the MCP protocol.
It combines HybridSearch (Dense + Sparse + RRF Fusion) with optional Reranking
to find relevant documents and return formatted results with citations.

Usage via MCP:
    Tool name: query_knowledge_hub
    Input schema:
        - query (string, required): The search query
        - top_k (integer, optional): Number of results to return (default: 5)
        - collection (string, optional): Limit search to specific collection
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from mcp import types

from src.core.response.response_builder import ResponseBuilder, MCPToolResponse
from src.core.settings import load_settings, resolve_path, Settings
from src.core.trace import TraceContext, TraceCollector
from src.core.types import RetrievalResult

if TYPE_CHECKING:
    from src.core.query_engine.hybrid_search import HybridSearch
    from src.core.query_engine.reranker import CoreReranker

logger = logging.getLogger(__name__)


# Tool metadata
TOOL_NAME = "query_knowledge_hub"
TOOL_DESCRIPTION = """Search the knowledge base for relevant documents.

This tool uses hybrid search (semantic + keyword) to find the most relevant 
documents matching your query. Results include source citations for reference.

Parameters:
- query: Your search question or keywords
- top_k: Maximum number of results (default: 5)
- collection: Limit search to a specific document collection
"""

TOOL_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "The search query or question to find relevant documents for.",
        },
        "top_k": {
            "type": "integer",
            "description": "Maximum number of results to return.",
            "default": 5,
            "minimum": 1,
            "maximum": 20,
        },
        "collection": {
            "type": "string",
            "description": "Optional collection name to limit the search scope.",
        },
    },
    "required": ["query"],
}


@dataclass
class QueryKnowledgeHubConfig:
    """Configuration for query_knowledge_hub tool.
    
    Attributes:
        default_top_k: Default number of results if not specified
        max_top_k: Maximum allowed top_k value
        default_collection: Default collection if not specified
        enable_rerank: Whether to apply reranking
    """
    default_top_k: int = 5
    max_top_k: int = 20
    default_collection: str = "default"
    enable_rerank: bool = True
    context_window: int = 1


class QueryKnowledgeHubTool:
    """MCP Tool for knowledge base queries.
    
    This class encapsulates the query_knowledge_hub tool logic,
    coordinating HybridSearch and Reranker to produce formatted results.
    
    Design Principles:
    - Lazy initialization: Components created on first use
    - Error resilience: Graceful handling of search/rerank failures
    - Configurable: All parameters from settings.yaml
    
    Example:
        >>> tool = QueryKnowledgeHubTool(settings)
        >>> result = await tool.execute(query="Azure 配置", top_k=5)
        >>> print(result.content)
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        config: Optional[QueryKnowledgeHubConfig] = None,
        hybrid_search: Optional[HybridSearch] = None,
        reranker: Optional[CoreReranker] = None,
        response_builder: Optional[ResponseBuilder] = None,
    ) -> None:
        """Initialize QueryKnowledgeHubTool.
        
        Args:
            settings: Application settings. If None, loaded from default path.
            config: Tool configuration. If None, uses defaults.
            hybrid_search: Optional pre-configured HybridSearch instance.
            reranker: Optional pre-configured CoreReranker instance.
            response_builder: Optional pre-configured ResponseBuilder instance.
        """
        self._settings = settings
        self.config = config or QueryKnowledgeHubConfig()
        self._hybrid_search = hybrid_search
        self._reranker = reranker
        self._embedding_client = None
        self._response_builder = response_builder or ResponseBuilder()
        
        # Track initialization state
        self._initialized = False
        self._current_collection: Optional[str] = None
        self._dense_repair_attempted: set[str] = set()
    
    @property
    def settings(self) -> Settings:
        """Get settings, loading if necessary."""
        if self._settings is None:
            self._settings = load_settings()
        return self._settings
    
    def _ensure_initialized(self, collection: str) -> None:
        """Ensure search components are initialized for the given collection.
        
        Caching strategy (balances speed vs freshness):
        - **Fully cached** (stateless, never go stale): embedding client,
          reranker, query processor, settings.
        - **Cached until collection changes**: vector store (ChromaDB
          PersistentClient reads from SQLite — sees data written by other
          processes), dense retriever, hybrid search.
        - **Auto-refreshes on every query**: BM25 sparse index — the
          ``SparseRetriever._ensure_index_loaded()`` always reloads from
          disk, so the cached SparseRetriever object is fine.
        
        Only when *collection* changes do we tear down and rebuild.
        
        Args:
            collection: Target collection name.
        """
        # Always rebuild vector_store and retriever components so that
        # data ingested by other processes (e.g. Dashboard) is visible
        # immediately without requiring an MCP Server restart.
        
        logger.info(f"Initializing query components for collection: {collection}")
        
        # Import here to avoid circular imports and allow lazy loading
        from src.core.query_engine.query_processor import QueryProcessor
        from src.core.query_engine.hybrid_search import create_hybrid_search
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.core.query_engine.sparse_retriever import create_sparse_retriever
        from src.core.query_engine.reranker import create_core_reranker
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory
        
        # === Fully cached components (stateless, never go stale) ===
        if self._embedding_client is None:
            self._embedding_client = EmbeddingFactory.create(self.settings)
        
        if self._reranker is None:
            self._reranker = create_core_reranker(settings=self.settings)
        
        # === Rebuild for new collection ===
        # ChromaDB PersistentClient uses SQLite under the hood —
        # concurrent readers see committed writes from other processes
        # (dashboard ingestion), so caching the client is safe.
        vector_store = VectorStoreFactory.create(
            self.settings,
            collection_name=collection,
        )
        
        dense_retriever = create_dense_retriever(
            settings=self.settings,
            embedding_client=self._embedding_client,
            vector_store=vector_store,
        )
        
        # BM25Indexer just holds the index dir path; the SparseRetriever
        # calls _ensure_index_loaded() on every search, which always
        # reloads from disk — so it picks up dashboard-written data.
        bm25_indexer = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{collection}")))
        sparse_retriever = create_sparse_retriever(
            settings=self.settings,
            bm25_indexer=bm25_indexer,
            vector_store=vector_store,
        )
        sparse_retriever.default_collection = collection
        
        query_processor = QueryProcessor()
        self._hybrid_search = create_hybrid_search(
            settings=self.settings,
            query_processor=query_processor,
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
        )
        
        self._current_collection = collection
        self._initialized = True
        logger.info(f"Query components initialized for collection: {collection}")
    
    async def execute(
        self,
        query: str,
        top_k: Optional[int] = None,
        collection: Optional[str] = None,
        source: str = "mcp",
    ) -> MCPToolResponse:
        """Execute the query_knowledge_hub tool.
        
        Args:
            query: Search query string.
            top_k: Maximum results to return.
            collection: Target collection name.
            source: Request source label written into trace metadata.
            
        Returns:
            MCPToolResponse with formatted content and citations.
            
        Raises:
            ValueError: If query is empty or invalid.
        """
        # Validate query
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        # Apply defaults
        effective_top_k = min(
            top_k or self.config.default_top_k,
            self.config.max_top_k
        )
        effective_collection = collection or self.config.default_collection
        
        logger.info(
            f"Executing query_knowledge_hub: query='{query[:50]}...', "
            f"top_k={effective_top_k}, collection={effective_collection}"
        )
        
        trace = TraceContext(trace_type="query")
        trace.metadata["query"] = query[:200]
        trace.metadata["top_k"] = effective_top_k
        trace.metadata["collection"] = effective_collection
        trace.metadata["source"] = source

        try:
            # Initialize components for collection
            # Run blocking I/O (embedding API, ChromaDB, BM25) in a thread
            # to avoid blocking the async event loop / MCP stdio transport
            import time as _time
            _init_t0 = _time.monotonic()
            await asyncio.to_thread(self._ensure_initialized, effective_collection)
            _init_elapsed = (_time.monotonic() - _init_t0) * 1000.0
            trace.record_stage("initialization", {
                "collection": effective_collection,
                "cold_start": _init_elapsed > 500,  # >500ms ≈ cold
            }, elapsed_ms=_init_elapsed)
            
            # Perform hybrid search (blocking: embedding API + DB queries)
            results = await asyncio.to_thread(
                self._perform_search, query, effective_top_k, trace,
            )
            
            # Apply reranking if enabled (may call LLM API)
            if self.config.enable_rerank and results:
                results = await asyncio.to_thread(
                    self._apply_rerank, query, results, effective_top_k, trace,
                )

            results = self._apply_query_constraints(query, results)
            results = await asyncio.to_thread(
                self._expand_result_contexts, results
            )
            
            # Build response
            response = self._response_builder.build(
                results=results,
                query=query,
                collection=effective_collection,
            )
            
            # Store final results in trace for dashboard display
            trace.metadata["final_results"] = [
                {
                    "chunk_id": r.chunk_id,
                    "score": round(r.score, 4),
                    "text": r.text or "",
                    "source": r.metadata.get("source_path", r.metadata.get("source", "")),
                    "title": r.metadata.get("title", ""),
                }
                for r in results
            ]
            response.metadata["final_results"] = trace.metadata["final_results"]

            logger.info(
                f"query_knowledge_hub completed: {len(results)} results, "
                f"is_empty={response.is_empty}"
            )
            
            TraceCollector().collect(trace)
            return response
            
        except Exception as e:
            logger.exception(f"query_knowledge_hub failed: {e}")
            TraceCollector().collect(trace)
            # Return error response
            return self._build_error_response(query, effective_collection, str(e))
    
    def _perform_search(
        self,
        query: str,
        top_k: int,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """Perform hybrid search.
        
        Args:
            query: Search query.
            top_k: Maximum results.
            trace: Optional TraceContext for observability.
            
        Returns:
            List of RetrievalResult.
        """
        if self._hybrid_search is None:
            raise RuntimeError("HybridSearch not initialized")
        
        # Use a larger initial retrieval for reranking
        initial_top_k = top_k * 2 if self.config.enable_rerank else top_k
        query_variants = self._generate_query_variants(query)
        aggregated_results: List[RetrievalResult] = []
        seen_chunk_ids: set[str] = set()
        dense_available = False
        
        try:
            for variant in query_variants:
                search_result = self._hybrid_search.search(
                    query=variant,
                    top_k=initial_top_k,
                    filters=None,
                    trace=trace,
                    return_details=True,
                )
                if not isinstance(search_result, list):
                    if not search_result.dense_error:
                        dense_available = True
                    dense_error = search_result.dense_error or ""
                    if self._should_repair_dense_index(dense_error):
                        collection = self._current_collection or self.config.default_collection
                        repaired = self._repair_dense_index(collection=collection, trace=trace)
                        if repaired:
                            search_result = self._hybrid_search.search(
                                query=variant,
                                top_k=initial_top_k,
                                filters=None,
                                trace=trace,
                                return_details=True,
                            )
                    variant_results = search_result.results
                else:
                    variant_results = search_result

                for result in variant_results:
                    if result.chunk_id in seen_chunk_ids:
                        continue
                    seen_chunk_ids.add(result.chunk_id)
                    aggregated_results.append(result)

            if aggregated_results and not dense_available:
                aggregated_results = self._rank_sparse_fallback_results(
                    query=query,
                    results=aggregated_results,
                )

            return aggregated_results[:initial_top_k]
        except Exception as e:
            logger.warning(f"Hybrid search failed: {e}")
            return []

    def _generate_query_variants(self, query: str) -> List[str]:
        """Generate targeted sub-queries for structured annual-report questions."""
        variants: List[str] = []
        seen: set[str] = set()

        def add_variant(text: str) -> None:
            normalized = " ".join(text.split())
            if not normalized or normalized in seen:
                return
            seen.add(normalized)
            variants.append(normalized)

        add_variant(query)

        years = sorted(self._extract_years(query))
        year_prefix = f"{years[0]}年 " if years else ""

        if "主要产品" in query:
            add_variant(f"{year_prefix}主要产品")
            add_variant(f"{year_prefix}公司主要产品")

        if "用途" in query:
            add_variant(f"{year_prefix}各类产品主要用途情况")
            add_variant(f"{year_prefix}主要用途情况")

        if "主要产品" in query and "用途" in query:
            add_variant(f"{year_prefix}主要产品 各类产品主要用途情况")
            add_variant(f"{year_prefix}公司主要产品 各类产品主要用途情况介绍如下")

        return variants

    def _rank_sparse_fallback_results(
        self,
        query: str,
        results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Prefer sparse fallback hits that actually cover the user's phrasing."""
        if not results:
            return results

        query_terms = [
            term for term in re.findall(r"[\u4e00-\u9fffA-Za-z0-9]{2,}", query)
            if not term.isdigit()
        ]
        phrase_hints = [
            phrase
            for phrase in (
                "主要产品",
                "主要用途",
                "用途情况",
                "产品情况",
                "主要产品情况",
                "主要产品和服务情况",
            )
            if phrase in query
        ]
        query_years = self._extract_years(query)

        def sort_key(result: RetrievalResult) -> tuple[int, int, float]:
            metadata = result.metadata or {}
            haystack = " ".join(
                str(part or "")
                for part in (
                    result.text,
                    metadata.get("title"),
                    metadata.get("source_path"),
                )
            ).lower()
            phrase_matches = sum(1 for phrase in phrase_hints if phrase.lower() in haystack)
            term_matches = sum(1 for term in query_terms if term.lower() in haystack)
            same_year = int(bool(self._extract_result_years(result) & query_years))
            return (phrase_matches * 10 + term_matches, same_year, result.score)

        return sorted(results, key=sort_key, reverse=True)

    def _should_repair_dense_index(self, dense_error: str) -> bool:
        """Check whether the dense index should be rebuilt automatically."""
        collection = self._current_collection or self.config.default_collection
        if collection in self._dense_repair_attempted:
            return False
        error_lower = dense_error.lower()
        return "cannot open header file" in error_lower

    def _repair_dense_index(
        self,
        collection: str,
        trace: Optional[Any] = None,
    ) -> bool:
        """Rebuild a broken dense index from stored documents and metadata."""
        if self._hybrid_search is None or self._embedding_client is None:
            return False

        dense_retriever = getattr(self._hybrid_search, "dense_retriever", None)
        vector_store = getattr(dense_retriever, "vector_store", None)
        chroma_collection = getattr(vector_store, "collection", None)
        if vector_store is None or chroma_collection is None:
            return False

        self._dense_repair_attempted.add(collection)
        logger.warning("Attempting automatic dense index rebuild for collection '%s'", collection)

        batch_size = min(
            max(getattr(getattr(self.settings, "ingestion", None), "batch_size", 10), 1),
            10,
        )
        offset = 0
        records: List[Dict[str, Any]] = []
        try:
            while True:
                batch = chroma_collection.get(
                    limit=batch_size,
                    offset=offset,
                    include=["metadatas", "documents"],
                )
                ids = batch.get("ids") or []
                docs = batch.get("documents") or []
                metas = batch.get("metadatas") or []
                if not ids:
                    break

                embeddings = self._embedding_client.embed([str(doc or "") for doc in docs], trace=trace)
                for idx, record_id in enumerate(ids):
                    metadata = dict(metas[idx] or {})
                    metadata["text"] = str(docs[idx] or "")
                    records.append(
                        {
                            "id": str(record_id),
                            "vector": embeddings[idx],
                            "metadata": metadata,
                        }
                    )
                offset += len(ids)

            if not records:
                logger.warning("Dense index rebuild skipped because collection '%s' has no records", collection)
                return False

            vector_store.clear(collection_name=collection, trace=trace)
            for start in range(0, len(records), batch_size):
                vector_store.upsert(records[start:start + batch_size], trace=trace)

            if trace is not None:
                trace.record_stage(
                    "dense_index_rebuild",
                    {
                        "collection": collection,
                        "record_count": len(records),
                    },
                )

            logger.info(
                "Dense index rebuild completed for collection '%s' with %s records",
                collection,
                len(records),
            )
            return True
        except Exception as exc:
            logger.exception("Automatic dense index rebuild failed for '%s': %s", collection, exc)
            return False
    
    def _apply_rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """Apply reranking to search results.
        
        Args:
            query: Original query.
            results: Search results to rerank.
            top_k: Final number of results.
            trace: Optional TraceContext for observability.
            
        Returns:
            Reranked results (or original if reranking fails).
        """
        if self._reranker is None or not self._reranker.is_enabled:
            return results[:top_k]
        
        try:
            rerank_result = self._reranker.rerank(
                query=query,
                results=results,
                top_k=top_k,
                trace=trace,
            )
            
            if rerank_result.used_fallback:
                logger.warning(
                    f"Reranker fallback: {rerank_result.fallback_reason}"
                )
            
            return rerank_result.results
        except Exception as e:
            logger.warning(f"Reranking failed, using original order: {e}")
            return results[:top_k]

    def _apply_query_constraints(
        self,
        query: str,
        results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Apply query-aware hard constraints such as report-year matching."""
        if not results:
            return results

        query_years = self._extract_years(query)
        if not query_years:
            return results

        exact_results: List[RetrievalResult] = []
        unknown_results: List[RetrievalResult] = []
        exact_sources: set[str] = set()

        for result in results:
            result_years = self._extract_result_years(result)
            source_key = self._result_source_key(result)

            if result_years & query_years:
                exact_results.append(result)
                if source_key:
                    exact_sources.add(source_key)
            elif not result_years:
                unknown_results.append(result)

        if exact_results:
            filtered: List[RetrievalResult] = []
            for result in results:
                source_key = self._result_source_key(result)
                result_years = self._extract_result_years(result)
                if result_years & query_years:
                    filtered.append(result)
                elif source_key and source_key in exact_sources and not result_years:
                    filtered.append(result)
            return filtered or exact_results

        # No exact year hits: drop explicitly conflicting years instead of answering with them.
        return unknown_results

    def _expand_result_contexts(
        self,
        results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Expand each result with adjacent chunks from the same source document.

        This reduces false "context incomplete" answers for structured PDFs such
        as annual reports where a heading lands in one chunk and the detailed
        explanation continues in the next chunk.
        """
        if not results:
            return results

        vector_store = self._get_vector_store()
        if vector_store is None or self.config.context_window <= 0:
            return results

        source_cache: Dict[str, Dict[int, Dict[str, Any]]] = {}
        expanded_results: List[RetrievalResult] = []

        for result in results:
            metadata = result.metadata or {}
            source_ref = metadata.get("source_ref")
            chunk_index = self._safe_int(metadata.get("chunk_index"))

            if not source_ref or chunk_index is None:
                expanded_results.append(result)
                continue

            chunks_by_index = source_cache.get(source_ref)
            if chunks_by_index is None:
                chunks_by_index = self._load_source_chunks(vector_store, source_ref)
                source_cache[source_ref] = chunks_by_index

            if not chunks_by_index:
                expanded_results.append(result)
                continue

            start = chunk_index - self.config.context_window
            end = chunk_index + self.config.context_window
            selected = [
                chunks_by_index[idx]
                for idx in range(start, end + 1)
                if idx in chunks_by_index
            ]

            if len(selected) <= 1:
                expanded_results.append(result)
                continue

            combined_text_parts = []
            context_chunk_indexes: List[int] = []
            for chunk in selected:
                chunk_text = str(chunk.get("text") or "").strip()
                if not chunk_text:
                    continue
                combined_text_parts.append(chunk_text)
                neighbor_index = self._safe_int(chunk.get("metadata", {}).get("chunk_index"))
                if neighbor_index is not None:
                    context_chunk_indexes.append(neighbor_index)

            if len(combined_text_parts) <= 1:
                expanded_results.append(result)
                continue

            expanded_metadata = metadata.copy()
            expanded_metadata["matched_chunk_id"] = result.chunk_id
            expanded_metadata["matched_chunk_index"] = chunk_index
            expanded_metadata["context_expanded"] = True
            expanded_metadata["context_chunk_indexes"] = ",".join(
                str(idx) for idx in context_chunk_indexes
            )

            expanded_results.append(
                RetrievalResult(
                    chunk_id=result.chunk_id,
                    score=result.score,
                    text="\n\n".join(combined_text_parts),
                    metadata=expanded_metadata,
                )
            )

        return expanded_results

    def _get_vector_store(self) -> Optional[Any]:
        """Return the active vector store if available."""
        if self._hybrid_search is None:
            return None
        dense_retriever = getattr(self._hybrid_search, "dense_retriever", None)
        return getattr(dense_retriever, "vector_store", None)

    def _load_source_chunks(
        self,
        vector_store: Any,
        source_ref: str,
    ) -> Dict[int, Dict[str, Any]]:
        """Load all chunks for a source_ref and index them by chunk_index."""
        try:
            records = vector_store.get_by_metadata({"source_ref": source_ref})
        except Exception as exc:
            logger.warning("Context expansion skipped for source_ref '%s': %s", source_ref, exc)
            return {}

        chunks_by_index: Dict[int, Dict[str, Any]] = {}
        for record in records:
            metadata = record.get("metadata", {}) or {}
            chunk_index = self._safe_int(metadata.get("chunk_index"))
            if chunk_index is None:
                continue
            chunks_by_index[chunk_index] = record
        return chunks_by_index

    @staticmethod
    def _safe_int(value: Any) -> Optional[int]:
        """Convert metadata values to int when possible."""
        try:
            if value is None or value == "":
                return None
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _extract_years(text: str) -> set[str]:
        """Extract 4-digit years from text."""
        if not text:
            return set()
        return set(re.findall(r"(?<!\d)(20\d{2})(?:年)?(?!\d)", str(text)))

    def _extract_result_years(self, result: RetrievalResult) -> set[str]:
        """Extract candidate years from result metadata and content."""
        metadata = result.metadata or {}
        candidates: List[str] = []

        for key in ("report_year", "year", "fiscal_year", "title", "source_path", "source"):
            value = metadata.get(key)
            if value:
                candidates.append(str(value))

        if result.text:
            candidates.append(result.text[:500])

        years: set[str] = set()
        for candidate in candidates:
            years.update(self._extract_years(candidate))
        return years

    @staticmethod
    def _result_source_key(result: RetrievalResult) -> str:
        """Build a stable source key for same-document grouping."""
        metadata = result.metadata or {}
        return str(
            metadata.get("source_ref")
            or metadata.get("source_path")
            or metadata.get("source")
            or ""
        )
    
    def _build_error_response(
        self,
        query: str,
        collection: str,
        error_message: str,
    ) -> MCPToolResponse:
        """Build error response.
        
        Args:
            query: Original query.
            collection: Target collection.
            error_message: Error description.
            
        Returns:
            MCPToolResponse indicating error.
        """
        content = f"## 查询失败\n\n"
        content += f"查询: **{query}**\n"
        content += f"集合: `{collection}`\n\n"
        content += f"**错误信息:** {error_message}\n\n"
        content += "请检查:\n"
        content += "- 数据库连接是否正常\n"
        content += "- 集合是否已创建并包含数据\n"
        content += "- 配置文件是否正确\n"
        
        return MCPToolResponse(
            content=content,
            citations=[],
            metadata={
                "query": query,
                "collection": collection,
                "error": error_message,
            },
            is_empty=True,
        )


# Module-level tool instance (lazy-initialized)
_tool_instance: Optional[QueryKnowledgeHubTool] = None


def get_tool_instance(settings: Optional[Settings] = None) -> QueryKnowledgeHubTool:
    """Get or create the tool instance.
    
    Args:
        settings: Optional settings to use for initialization.
        
    Returns:
        QueryKnowledgeHubTool instance.
    """
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = QueryKnowledgeHubTool(settings=settings)
    return _tool_instance


async def query_knowledge_hub_handler(
    query: str,
    top_k: int = 5,
    collection: Optional[str] = None,
) -> types.CallToolResult:
    """Handler function for MCP tool registration.
    
    This function is registered with the ProtocolHandler and called
    when the MCP client invokes the query_knowledge_hub tool.
    
    Supports multimodal responses - if search results contain images,
    the response will include ImageContent blocks alongside TextContent.
    
    Args:
        query: Search query string.
        top_k: Maximum number of results.
        collection: Optional collection name.
        
    Returns:
        MCP CallToolResult with content blocks (text and optionally images).
    """
    tool = get_tool_instance()
    
    try:
        response = await tool.execute(
            query=query,
            top_k=top_k,
            collection=collection,
        )
        
        # Use to_mcp_content() which handles multimodal (text + images)
        content_blocks = response.to_mcp_content()
        
        return types.CallToolResult(
            content=content_blocks,
            isError=response.is_empty and "error" in response.metadata,
        )
        
    except ValueError as e:
        # Invalid parameters
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=f"参数错误: {e}",
                )
            ],
            isError=True,
        )
    except Exception as e:
        # Internal error
        logger.exception(f"query_knowledge_hub handler error: {e}")
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=f"内部错误: 查询处理失败",
                )
            ],
            isError=True,
        )


def register_tool(protocol_handler) -> None:
    """Register query_knowledge_hub tool with the protocol handler.
    
    Args:
        protocol_handler: ProtocolHandler instance to register with.
    """
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=query_knowledge_hub_handler,
    )
    logger.info(f"Registered MCP tool: {TOOL_NAME}")
