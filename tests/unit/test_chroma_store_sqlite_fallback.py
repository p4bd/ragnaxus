from types import SimpleNamespace

from src.libs.vector_store.chroma_store import ChromaStore


class _BrokenCollection:
    metadata = {"hnsw:space": "cosine"}

    def get(self, **kwargs):
        raise RuntimeError("metadata segment mismatch")


def _build_store(tmp_path):
    store = ChromaStore.__new__(ChromaStore)
    store.collection_name = "annual_reports_v2"
    store.collection = _BrokenCollection()
    store.sqlite_db_path = tmp_path / "chroma.sqlite3"
    return store


def _seed_sqlite(db_path):
    import sqlite3

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT, seq_id BLOB, created_at TIMESTAMP)")
    cur.execute("CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT, int_value INTEGER, float_value REAL, bool_value INTEGER)")
    cur.execute("INSERT INTO embeddings (id, segment_id, embedding_id, seq_id) VALUES (1, 'seg', 'chunk-1', X'01')")
    rows = [
        (1, "text", "主要产品包括自动化设备和治具产品", None, None, None),
        (1, "source_ref", "doc_1", None, None, None),
        (1, "chunk_index", None, 7, None, None),
        (1, "source_path", "annual_report_2025.pdf", None, None, None),
    ]
    cur.executemany(
        "INSERT INTO embedding_metadata (id, key, string_value, int_value, float_value, bool_value) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


def test_get_by_ids_uses_sqlite_fallback_when_chroma_read_fails(tmp_path):
    store = _build_store(tmp_path)
    _seed_sqlite(store.sqlite_db_path)

    records = store.get_by_ids(["chunk-1"])

    assert records[0]["id"] == "chunk-1"
    assert "自动化设备" in records[0]["text"]
    assert records[0]["metadata"]["source_ref"] == "doc_1"
    assert records[0]["metadata"]["chunk_index"] == 7


def test_get_by_metadata_uses_sqlite_fallback_when_chroma_read_fails(tmp_path):
    store = _build_store(tmp_path)
    _seed_sqlite(store.sqlite_db_path)

    records = store.get_by_metadata({"source_ref": "doc_1"})

    assert len(records) == 1
    assert records[0]["id"] == "chunk-1"
    assert records[0]["metadata"]["source_path"] == "annual_report_2025.pdf"
