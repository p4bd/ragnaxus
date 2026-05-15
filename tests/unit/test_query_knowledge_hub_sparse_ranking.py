from src.core.types import RetrievalResult
from src.mcp_server.tools.query_knowledge_hub import QueryKnowledgeHubTool


def test_rank_sparse_fallback_results_prefers_product_use_chunk():
    tool = QueryKnowledgeHubTool()
    results = [
        RetrievalResult(
            chunk_id="finance",
            score=9.9,
            text="2025年主要会计数据和净利润情况。",
            metadata={"source_path": "annual_report_2025.pdf", "page_num": 10},
        ),
        RetrievalResult(
            chunk_id="products",
            score=8.5,
            text="2、主要产品情况 公司主要产品包括自动化设备、自动化产线和治具类产品。各类产品主要用途情况介绍如下。",
            metadata={"source_path": "annual_report_2025.pdf", "page_num": 11},
        ),
    ]

    ranked = tool._rank_sparse_fallback_results(
        "2025年公司主要产品包括什么产品。各类产品主要用途情况有什么",
        results,
    )

    assert [result.chunk_id for result in ranked] == ["products", "finance"]
