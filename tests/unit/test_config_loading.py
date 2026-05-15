"""Tests for settings loading and validation."""

from __future__ import annotations

from pathlib import Path
import textwrap

import pytest

from src.core.settings import (
    DEFAULT_CHROMA_PERSIST_DIRECTORY,
    SettingsError,
    load_settings,
    normalize_chroma_persist_directory,
)


def _write_yaml(path: Path, content: str) -> None:
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def test_load_settings_success(tmp_path: Path) -> None:
    config = """
    llm:
      provider: openai
      model: gpt-4o-mini
      temperature: 0.0
      max_tokens: 1024
    embedding:
      provider: openai
      model: text-embedding-3-small
      dimensions: 1536
    vector_store:
      provider: chroma
      persist_directory: ./data/db/chroma
      collection_name: knowledge_hub
    retrieval:
      dense_top_k: 20
      sparse_top_k: 20
      fusion_top_k: 10
      rrf_k: 60
    rerank:
      enabled: false
      provider: none
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_k: 5
    evaluation:
      enabled: false
      provider: custom
      metrics:
        - hit_rate
        - mrr
    observability:
      log_level: INFO
      trace_enabled: true
      trace_file: ./logs/traces.jsonl
      structured_logging: true
    ingestion:
      chunk_size: 1000
      chunk_overlap: 200
      splitter: recursive
      batch_size: 100
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    settings = load_settings(settings_path)

    assert settings.llm.provider == "openai"
    assert settings.embedding.dimensions == 1536
    assert settings.vector_store.collection_name == "knowledge_hub"
    assert settings.retrieval.rrf_k == 60
    assert settings.rerank.provider == "none"
    assert settings.evaluation.metrics == ["hit_rate", "mrr"]
    assert settings.observability.log_level == "INFO"
    assert settings.ingestion is not None


def test_missing_required_field_raises_error(tmp_path: Path) -> None:
    config = """
    llm:
      provider: openai
      model: gpt-4o-mini
      temperature: 0.0
      max_tokens: 1024
    embedding:
      model: text-embedding-3-small
      dimensions: 1536
    vector_store:
      provider: chroma
      persist_directory: ./data/db/chroma
      collection_name: knowledge_hub
    retrieval:
      dense_top_k: 20
      sparse_top_k: 20
      fusion_top_k: 10
      rrf_k: 60
    rerank:
      enabled: false
      provider: none
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_k: 5
    evaluation:
      enabled: false
      provider: custom
      metrics:
        - hit_rate
    observability:
      log_level: INFO
      trace_enabled: true
      trace_file: ./logs/traces.jsonl
      structured_logging: true
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    with pytest.raises(SettingsError, match="embedding.provider"):
        load_settings(settings_path)


def test_normalize_chroma_persist_directory_keeps_relative_path() -> None:
    assert normalize_chroma_persist_directory("./data/db/chroma") == "./data/db/chroma"


def test_normalize_chroma_persist_directory_rewrites_external_absolute_path(
    tmp_path: Path,
) -> None:
    external_dir = tmp_path / "external-chroma"
    external_dir.mkdir()
    (external_dir / "chroma.sqlite3").write_text("legacy", encoding="utf-8")

    repo_root = tmp_path / "repo"
    target_dir = repo_root / "data" / "db" / "chroma"

    normalized = normalize_chroma_persist_directory(external_dir, repo_root=repo_root)

    assert normalized == DEFAULT_CHROMA_PERSIST_DIRECTORY
    assert (target_dir / "chroma.sqlite3").read_text(encoding="utf-8") == "legacy"


def test_normalize_chroma_persist_directory_preserves_existing_local_data(
    tmp_path: Path,
) -> None:
    external_dir = tmp_path / "external-chroma"
    external_dir.mkdir()
    (external_dir / "chroma.sqlite3").write_text("legacy", encoding="utf-8")

    repo_root = tmp_path / "repo"
    target_dir = repo_root / "data" / "db" / "chroma"
    target_dir.mkdir(parents=True)
    (target_dir / "chroma.sqlite3").write_text("local", encoding="utf-8")

    normalized = normalize_chroma_persist_directory(external_dir, repo_root=repo_root)

    assert normalized == DEFAULT_CHROMA_PERSIST_DIRECTORY
    assert (target_dir / "chroma.sqlite3").read_text(encoding="utf-8") == "local"
