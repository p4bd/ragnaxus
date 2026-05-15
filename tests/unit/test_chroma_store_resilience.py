from types import SimpleNamespace
from unittest.mock import patch

from src.libs.vector_store.chroma_store import ChromaStore


def _build_settings():
    return SimpleNamespace(
        vector_store=SimpleNamespace(
            provider="chroma",
            persist_directory="./data/db/chroma",
            collection_name="knowledge_hub",
        )
    )


def test_init_survives_collection_count_probe_failure():
    settings = _build_settings()

    fake_collection = SimpleNamespace(
        count=lambda: (_ for _ in ()).throw(RuntimeError("metadata type mismatch")),
        metadata={"hnsw:space": "cosine"},
    )
    fake_client = SimpleNamespace(
        get_or_create_collection=lambda **kwargs: fake_collection,
    )

    with patch("src.libs.vector_store.chroma_store.CHROMADB_AVAILABLE", True), \
         patch("src.libs.vector_store.chroma_store.suppress_chroma_telemetry_logs"), \
         patch("src.libs.vector_store.chroma_store.repair_chroma_sqlite_config"), \
         patch("src.libs.vector_store.chroma_store.chromadb.PersistentClient", return_value=fake_client), \
         patch("src.libs.vector_store.chroma_store.ChromaSettings", return_value=object()):
        store = ChromaStore(settings=settings)

    assert store.collection is fake_collection
    assert store.collection_name == "knowledge_hub"
