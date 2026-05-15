from unittest.mock import MagicMock

from src.core.types import RetrievalResult
from src.mcp_server.tools.query_knowledge_hub import QueryKnowledgeHubTool


class _FakeVectorStore:
    def __init__(self):
        self.calls = []

    def get_by_metadata(self, filter_dict, trace=None, **kwargs):
        self.calls.append(filter_dict)
        return [
            {
                "id": "doc_0000",
                "text": "公司主要产品包括自动化设备、自动化产线和治具类产品。",
                "metadata": {"source_ref": "doc", "chunk_index": 0, "source_path": "annual.pdf"},
            },
            {
                "id": "doc_0001",
                "text": "各类产品主要用途情况介绍如下：自动化设备用于精密装配，自动化产线用于整线生产，治具类产品用于定位和检测。",
                "metadata": {"source_ref": "doc", "chunk_index": 1, "source_path": "annual.pdf"},
            },
            {
                "id": "doc_0002",
                "text": "公司持续拓展新能源和半导体等领域。",
                "metadata": {"source_ref": "doc", "chunk_index": 2, "source_path": "annual.pdf"},
            },
        ]


def test_expand_result_contexts_merges_adjacent_chunks():
    vector_store = _FakeVectorStore()
    tool = QueryKnowledgeHubTool()
    tool._hybrid_search = MagicMock()
    tool._hybrid_search.dense_retriever = MagicMock()
    tool._hybrid_search.dense_retriever.vector_store = vector_store

    results = [
        RetrievalResult(
            chunk_id="doc_0000",
            score=0.9,
            text="公司主要产品包括自动化设备、自动化产线和治具类产品。",
            metadata={
                "source_ref": "doc",
                "chunk_index": 0,
                "source_path": "annual.pdf",
            },
        )
    ]

    expanded = tool._expand_result_contexts(results)

    assert len(expanded) == 1
    assert "各类产品主要用途情况介绍如下" in expanded[0].text
    assert expanded[0].metadata["context_expanded"] is True
    assert expanded[0].metadata["matched_chunk_id"] == "doc_0000"
    assert vector_store.calls == [{"source_ref": "doc"}]


def test_expand_result_contexts_keeps_original_when_metadata_missing():
    tool = QueryKnowledgeHubTool()

    result = RetrievalResult(
        chunk_id="chunk_1",
        score=0.5,
        text="原始内容",
        metadata={"source_path": "annual.pdf"},
    )

    expanded = tool._expand_result_contexts([result])

    assert expanded[0].text == "原始内容"
    assert expanded[0].metadata == {"source_path": "annual.pdf"}


def test_apply_query_constraints_filters_conflicting_years():
    tool = QueryKnowledgeHubTool()
    results = [
        RetrievalResult(
            chunk_id="r1",
            score=0.9,
            text="2025年公司主要产品包括自动化设备。",
            metadata={"source_path": "annual_report_2025.pdf", "source_ref": "doc_2025"},
        ),
        RetrievalResult(
            chunk_id="r2",
            score=0.85,
            text="2023年公司主要产品包括视觉系统。",
            metadata={"source_path": "annual_report_2023.pdf", "source_ref": "doc_2023"},
        ),
    ]

    filtered = tool._apply_query_constraints("2025年公司主要产品包括什么产品", results)

    assert [r.chunk_id for r in filtered] == ["r1"]


def test_apply_query_constraints_drops_only_conflicting_years_when_no_exact_hit():
    tool = QueryKnowledgeHubTool()
    results = [
        RetrievalResult(
            chunk_id="r1",
            score=0.9,
            text="公司主要产品包括自动化设备。",
            metadata={"source_path": "unknown_report.pdf"},
        ),
        RetrievalResult(
            chunk_id="r2",
            score=0.85,
            text="2023年公司主要产品包括视觉系统。",
            metadata={"source_path": "annual_report_2023.pdf"},
        ),
    ]

    filtered = tool._apply_query_constraints("2025年公司主要产品包括什么产品", results)

    assert [r.chunk_id for r in filtered] == ["r1"]


def test_generate_query_variants_for_annual_report_question():
    tool = QueryKnowledgeHubTool()

    variants = tool._generate_query_variants(
        "2025年公司主要产品包括什么产品。各类产品主要用途情况有什么"
    )

    assert variants[0] == "2025年公司主要产品包括什么产品。各类产品主要用途情况有什么"
    assert "2025年 主要产品" in variants
    assert "2025年 各类产品主要用途情况" in variants
    assert "2025年 主要产品 各类产品主要用途情况" in variants
