"""Focused tests for structured annual-report style queries."""

from src.core.query_engine.query_processor import QueryProcessor


def test_annual_report_section_query_keeps_structured_keywords() -> None:
    processor = QueryProcessor()

    result = processor.process(
        "2025年第三节 管理层讨论与分析 "
        "一、报告期内公司所从事的主要业务、经营模式、行业情况说明，这里讲了什么"
    )

    assert "2025" in result.keywords
    assert "第三节" in result.keywords
    assert "管理层讨论与分析" in result.keywords
    assert "主要业务" in result.keywords
    assert "经营模式" in result.keywords
    assert "行业情况说明" in result.keywords
    assert "这里讲了什么" not in result.keywords


def test_section_clause_is_preserved_without_question_suffix() -> None:
    processor = QueryProcessor()

    result = processor.process(
        "第三节 管理层讨论与分析 一、报告期内公司所从事的主要业务、经营模式、行业情况说明是什么"
    )

    assert "第三节" in result.keywords
    assert "管理层讨论与分析" in result.keywords
    assert "报告期内公司所从事的主要业务" in result.keywords
    assert "经营模式" in result.keywords
    assert "行业情况说明" in result.keywords
