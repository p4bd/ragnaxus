import json
import sqlite3
import struct

from src.libs.vector_store.chroma_store import ChromaStore


class _BrokenCollection:
    metadata = {"hnsw:space": "cosine"}

    def query(self, **kwargs):
        raise RuntimeError("metadata segment mismatch")


def _build_store(tmp_path):
    store = ChromaStore.__new__(ChromaStore)
    store.collection_name = "annual_reports_v2"
    store.collection_id = "collection-123"
    store._queue_topic = "persistent://default/default/collection-123"
    store.collection = _BrokenCollection()
    store.sqlite_db_path = tmp_path / "chroma.sqlite3"
    return store


def _pack(values):
    return struct.pack(f"<{len(values)}f", *values)


def _seed_queue(db_path):
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE embeddings_queue (
            seq_id INTEGER PRIMARY KEY,
            created_at TIMESTAMP,
            operation INTEGER,
            topic TEXT,
            id TEXT,
            vector BLOB,
            encoding TEXT,
            metadata TEXT
        )
        """
    )
    rows = [
        (
            1,
            None,
            0,
            "persistent://default/default/collection-123",
            "chunk-products",
            _pack([1.0, 0.0, 0.0, 0.0]),
            "FLOAT32",
            json.dumps(
                {
                    "text": "公司主要产品包括自动化设备、自动化产线和治具类产品。",
                    "source_path": "annual_report_2025.pdf",
                    "page_num": 11,
                },
                ensure_ascii=False,
            ),
        ),
        (
            2,
            None,
            0,
            "persistent://default/default/collection-123",
            "chunk-finance",
            _pack([0.0, 1.0, 0.0, 0.0]),
            "FLOAT32",
            json.dumps(
                {
                    "text": "扣除股份支付影响后的净利润为615,884,632.72元。",
                    "source_path": "annual_report_2025.pdf",
                    "page_num": 9,
                },
                ensure_ascii=False,
            ),
        ),
    ]
    cur.executemany(
        """
        INSERT INTO embeddings_queue
        (seq_id, created_at, operation, topic, id, vector, encoding, metadata)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()


def test_query_uses_embeddings_queue_fallback_when_chroma_query_fails(tmp_path):
    store = _build_store(tmp_path)
    _seed_queue(store.sqlite_db_path)

    results = store.query(vector=[1.0, 0.0, 0.0, 0.0], top_k=2)

    assert [item["id"] for item in results] == ["chunk-products", "chunk-finance"]
    assert "主要产品包括自动化设备" in results[0]["text"]
    assert results[0]["score"] > results[1]["score"]


def test_query_queue_fallback_applies_metadata_filters(tmp_path):
    store = _build_store(tmp_path)
    _seed_queue(store.sqlite_db_path)

    results = store.query(
        vector=[1.0, 0.0, 0.0, 0.0],
        top_k=5,
        filters={"page_num": 9},
    )

    assert len(results) == 1
    assert results[0]["id"] == "chunk-finance"
