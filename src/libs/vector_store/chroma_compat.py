"""Compatibility helpers for local ChromaDB persistence.

Some ChromaDB 0.6.x builds fail to open collections whose ``config_json_str``
was stored as an empty JSON object (``{}``) by earlier local runs.  When that
occurs, Chroma raises ``KeyError: '_type'`` while listing or opening
collections.

This module repairs the SQLite metadata in-place before the client is created.
The repair is idempotent and only touches collections whose configuration JSON
is missing the required ``_type`` marker.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def repair_chroma_sqlite_config(persist_directory: Path) -> int:
    """Repair legacy Chroma collection config rows if needed.

    Args:
        persist_directory: Directory that contains ``chroma.sqlite3``.

    Returns:
        Number of collection rows updated.
    """
    db_path = persist_directory / "chroma.sqlite3"
    if not db_path.exists():
        return 0

    repaired = 0
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()

        try:
            cur.execute("PRAGMA table_info(collections)")
            columns = {row[1] for row in cur.fetchall()}
        except sqlite3.DatabaseError as exc:
            logger.warning("Failed to inspect Chroma collections table: %s", exc)
            return 0

        if "config_json_str" not in columns:
            return 0

        cur.execute("SELECT id, name, config_json_str FROM collections")
        rows = cur.fetchall()

        for collection_id, collection_name, config_json_str in rows:
            if not _needs_config_repair(config_json_str):
                continue

            space = _load_hnsw_space(cur, collection_id)
            config = _build_collection_config(space=space)
            cur.execute(
                "UPDATE collections SET config_json_str = ? WHERE id = ?",
                (json.dumps(config), collection_id),
            )
            repaired += 1
            logger.info(
                "Repaired legacy Chroma config for collection '%s' in %s",
                collection_name,
                db_path,
            )

        if repaired:
            conn.commit()

    return repaired


def suppress_chroma_telemetry_logs() -> None:
    """Reduce known noisy Chroma telemetry logs."""
    logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)


def get_collection_name(collection: Any) -> str:
    """Return a collection name for both 0.6.x string names and collection objects."""
    if isinstance(collection, str):
        return collection
    return str(getattr(collection, "name"))


def _needs_config_repair(config_json_str: object) -> bool:
    if config_json_str is None:
        return True
    if not isinstance(config_json_str, str):
        return True

    try:
        parsed = json.loads(config_json_str)
    except json.JSONDecodeError:
        return True

    return not isinstance(parsed, dict) or "_type" not in parsed


def _load_hnsw_space(cur: sqlite3.Cursor, collection_id: str) -> str:
    cur.execute(
        """
        SELECT str_value
        FROM collection_metadata
        WHERE collection_id = ? AND key = 'hnsw:space'
        LIMIT 1
        """,
        (collection_id,),
    )
    row = cur.fetchone()
    if row and row[0] in {"l2", "ip", "cosine"}:
        return str(row[0])
    return "l2"


def _build_collection_config(space: str) -> dict[str, object]:
    num_threads = max(1, os.cpu_count() or 1)
    return {
        "hnsw_configuration": {
            "space": space,
            "ef_construction": 100,
            "ef_search": 100,
            "num_threads": num_threads,
            "M": 16,
            "resize_factor": 1.2,
            "batch_size": 100,
            "sync_threshold": 1000,
            "_type": "HNSWConfigurationInternal",
        },
        "_type": "CollectionConfigurationInternal",
    }
