import asyncio

from src.core.response.response_builder import MCPToolResponse
from src.core.types import RetrievalResult
from src.mcp_server.tools.query_knowledge_hub import QueryKnowledgeHubTool


class _StubResponseBuilder:
    def build(self, results, query, collection):
        return MCPToolResponse(content="ok", metadata={"query": query, "collection": collection})


class _StubHybridSearch:
    def search(self, **kwargs):
        return [self.result]


def test_execute_exposes_final_results_in_response_metadata():
    tool = QueryKnowledgeHubTool(response_builder=_StubResponseBuilder())
    tool._ensure_initialized = lambda collection: None
    tool._current_collection = "annual_reports_v2"
    tool._hybrid_search = _StubHybridSearch()
    tool._hybrid_search.result = RetrievalResult(
        chunk_id="chunk-1",
        score=1.23,
        text="主要产品包括自动化设备。",
        metadata={"source_path": "annual_report_2025.pdf", "title": "主要产品情况"},
    )
    tool._reranker = None

    response = asyncio.run(
        tool.execute(
            query="2025年公司主要产品包括什么产品",
            top_k=5,
            collection="annual_reports_v2",
            source="test",
        )
    )

    assert "final_results" in response.metadata
    assert response.metadata["final_results"][0]["chunk_id"] == "chunk-1"
    assert response.metadata["final_results"][0]["text"] == "主要产品包括自动化设备。"
