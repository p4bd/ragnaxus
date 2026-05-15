"""ChromaDB VectorStore implementation.

This module provides a concrete implementation of BaseVectorStore using ChromaDB,
a lightweight, open-source embedding database designed for local-first deployment.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

from src.core.settings import resolve_path
from src.libs.vector_store.base_vector_store import BaseVectorStore
from src.libs.vector_store.chroma_compat import (
    repair_chroma_sqlite_config,
    suppress_chroma_telemetry_logs,
)

if TYPE_CHECKING:
    from src.core.settings import Settings

logger = logging.getLogger(__name__)


class ChromaStore(BaseVectorStore):
    """ChromaDB implementation of VectorStore.
    
    This class provides local-first, persistent vector storage using ChromaDB.
    It supports upsert, query, and metadata filtering operations.
    
    Design Principles Applied:
    - Pluggable: Implements BaseVectorStore interface, swappable with other providers.
    - Config-Driven: All settings (persist_directory, collection_name) from settings.yaml.
    - Idempotent: upsert operations with same ID overwrite existing records.
    - Observable: Accepts optional TraceContext (reserved for Stage F).
    - Fail-Fast: Validates dependencies and configuration on initialization.
    
    Attributes:
        client: ChromaDB client instance.
        collection: ChromaDB collection for storing vectors.
        collection_name: Name of the collection.
        persist_directory: Directory path for persistent storage.
    
    Example:
        >>> settings = Settings.load('config/settings.yaml')
        >>> store = ChromaStore(settings=settings)
        >>> records = [
        ...     {
        ...         'id': 'doc1_chunk0',
        ...         'vector': [0.1, 0.2, 0.3],
        ...         'metadata': {'source': 'doc1.pdf'}
        ...     }
        ... ]
        >>> store.upsert(records)
        >>> results = store.query([0.1, 0.2, 0.3], top_k=5)
    """
    
    def __init__(self, settings: Settings, **kwargs: Any) -> None:
        """Initialize ChromaStore with configuration.
        
        Args:
            settings: Application settings containing vector_store configuration.
            **kwargs: Optional overrides for collection_name or persist_directory.
        
        Raises:
            ImportError: If chromadb package is not installed.
            ValueError: If required configuration is missing.
            RuntimeError: If ChromaDB client initialization fails.
        """
        if not CHROMADB_AVAILABLE:
            raise ImportError(
                "chromadb package is required for ChromaStore. "
                "Install it with: pip install chromadb"
            )
        
        # Extract configuration
        try:
            vector_store_config = settings.vector_store
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.vector_store. "
                "Please ensure 'vector_store' section exists in settings.yaml"
            ) from e
        
        # Collection name (allow override)
        self.collection_name = kwargs.get(
            'collection_name',
            getattr(vector_store_config, 'collection_name', 'knowledge_hub')
        )
        
        # Persist directory (allow override)
        persist_dir_str = kwargs.get(
            'persist_directory',
            getattr(vector_store_config, 'persist_directory', './data/db/chroma')
        )
        self.persist_directory = resolve_path(persist_dir_str)
        self.sqlite_db_path = self.persist_directory / "chroma.sqlite3"
        self.collection_id = self._load_collection_id()
        self._queue_topic = self._build_queue_topic(self.collection_id)
        
        # Ensure persist directory exists
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        suppress_chroma_telemetry_logs()
        repair_chroma_sqlite_config(self.persist_directory)
        
        logger.info(
            f"Initializing ChromaStore: collection='{self.collection_name}', "
            f"persist_directory='{self.persist_directory}'"
        )
        
        # Initialize ChromaDB client with persistent storage
        try:
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                )
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize ChromaDB client at '{self.persist_directory}': {e}"
            ) from e
        
        # Get or create collection
        try:
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to get or create collection '{self.collection_name}': {e}"
            ) from e
        
        count_suffix = ""
        try:
            count_suffix = f" Collection count: {self.collection.count()}"
        except Exception as e:
            logger.warning(
                "ChromaStore collection count probe failed for '%s': %s. "
                "Continuing with lazy runtime access so sparse/BM25 fallback can still work.",
                self.collection_name,
                e,
            )

        logger.info(
            "ChromaStore initialized successfully.%s",
            count_suffix,
        )
    
    def upsert(
        self,
        records: List[Dict[str, Any]],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Insert or update records in ChromaDB.
        
        Args:
            records: List of records to upsert. Each record must have:
                - 'id': Unique identifier (str)
                - 'vector': Embedding vector (List[float])
                - 'metadata': Optional metadata dict
            trace: Optional TraceContext for observability (reserved for Stage F).
            **kwargs: Provider-specific parameters (unused for Chroma).
        
        Raises:
            ValueError: If records list is empty or contains invalid entries.
            RuntimeError: If the upsert operation fails.
        """
        # Validate records
        self.validate_records(records)
        
        # Prepare data for ChromaDB
        ids = []
        embeddings = []
        metadatas = []
        documents = []  # ChromaDB requires documents field
        
        for record in records:
            ids.append(str(record['id']))
            embeddings.append(record['vector'])
            
            # Metadata: extract or default to empty dict
            metadata = record.get('metadata', {})
            # Ensure all metadata values are JSON-serializable
            # ChromaDB requires string, int, float, or bool values
            sanitized_metadata = self._sanitize_metadata(metadata)
            
            # ChromaDB requires non-empty metadata dict
            if not sanitized_metadata:
                sanitized_metadata = {'_placeholder': 'true'}
            
            metadatas.append(sanitized_metadata)
            
            # Document: use metadata.text if available, otherwise use id
            document = metadata.get('text', record['id'])
            documents.append(str(document))
        
        # Perform upsert (ChromaDB's add() is idempotent with same IDs)
        try:
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents,
            )
            logger.debug(f"Successfully upserted {len(records)} records to ChromaDB")
        except Exception as e:
            raise RuntimeError(
                f"Failed to upsert {len(records)} records to ChromaDB: {e}"
            ) from e
    
    def query(
        self,
        vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Query ChromaDB for similar vectors.
        
        Args:
            vector: Query vector (embedding) to search for.
            top_k: Maximum number of results to return.
            filters: Optional metadata filters (e.g., {'source': 'doc1.pdf'}).
            trace: Optional TraceContext for observability (reserved for Stage F).
            **kwargs: Provider-specific parameters (unused for Chroma).
        
        Returns:
            List of matching records, sorted by similarity (descending).
            Each record contains:
                - 'id': Record identifier
                - 'score': Similarity score (1.0 = identical, 0.0 = orthogonal)
                - 'metadata': Associated metadata
        
        Raises:
            ValueError: If vector is empty or top_k is invalid.
            RuntimeError: If the query operation fails.
        """
        # Validate query parameters
        self.validate_query_vector(vector, top_k)
        
        # Build ChromaDB where clause from filters
        where_clause = self._build_where_clause(filters) if filters else None
        
        # Perform query
        try:
            results = self.collection.query(
                query_embeddings=[vector],
                n_results=top_k,
                where=where_clause,
                include=["metadatas", "distances", "documents"]
            )
        except Exception as e:
            fallback_results = self._query_via_sqlite_queue(
                vector=vector,
                top_k=top_k,
                filters=filters,
            )
            if fallback_results:
                logger.warning(
                    "ChromaDB query failed for collection '%s', using embeddings_queue fallback: %s",
                    self.collection_name,
                    e,
                )
                return fallback_results
            raise RuntimeError(
                f"Failed to query ChromaDB with top_k={top_k}: {e}"
            ) from e
        
        # Transform results to standard format
        # ChromaDB returns nested lists: [[id1, id2, ...]]
        output = []
        
        if results and results['ids'] and results['ids'][0]:
            ids = results['ids'][0]
            distances = results['distances'][0] if 'distances' in results else [0.0] * len(ids)
            metadatas = results['metadatas'][0] if 'metadatas' in results else [{}] * len(ids)
            documents = results['documents'][0] if 'documents' in results else [''] * len(ids)
            
            for i, record_id in enumerate(ids):
                # Convert distance to similarity score
                # ChromaDB returns cosine distance (0=identical, 2=opposite)
                # Convert to similarity: score = 1 - (distance / 2)
                distance = distances[i]
                score = 1.0 - (distance / 2.0)
                
                output.append({
                    'id': record_id,
                    'score': max(0.0, score),  # Clamp to [0, 1]
                    'text': documents[i] if documents[i] else '',  # Include text from documents
                    'metadata': metadatas[i] if metadatas[i] else {}
                })
        
        logger.debug(f"Query returned {len(output)} results")
        return output
    
    def delete(
        self,
        ids: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Delete records from ChromaDB by IDs.
        
        Args:
            ids: List of record IDs to delete.
            trace: Optional TraceContext for observability.
            **kwargs: Provider-specific parameters.
        
        Raises:
            ValueError: If ids list is empty.
            RuntimeError: If the delete operation fails.
        """
        if not ids:
            raise ValueError("IDs list cannot be empty")
        
        try:
            self.collection.delete(ids=[str(id_) for id_ in ids])
            logger.debug(f"Successfully deleted {len(ids)} records from ChromaDB")
        except Exception as e:
            raise RuntimeError(
                f"Failed to delete {len(ids)} records from ChromaDB: {e}"
            ) from e
    
    def clear(
        self,
        collection_name: Optional[str] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Clear all records from the ChromaDB collection.
        
        Args:
            collection_name: Optional collection name to clear. If None, clears current collection.
            trace: Optional TraceContext for observability.
            **kwargs: Provider-specific parameters.
        
        Raises:
            RuntimeError: If the clear operation fails.
        """
        try:
            target_collection = collection_name or self.collection_name
            
            # Delete and recreate collection (most efficient way to clear in Chroma)
            self.client.delete_collection(name=target_collection)
            self.collection = self.client.get_or_create_collection(
                name=target_collection,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Successfully cleared collection '{target_collection}'")
        except Exception as e:
            raise RuntimeError(
                f"Failed to clear collection '{collection_name or self.collection_name}': {e}"
            ) from e

    def delete_by_metadata(
        self,
        filter_dict: Dict[str, Any],
        trace: Optional[Any] = None,
    ) -> int:
        """Delete records matching a metadata filter.

        Args:
            filter_dict: Metadata key/value pairs to match
                (e.g. ``{"source_hash": "abc123"}``).
            trace: Optional TraceContext for observability.

        Returns:
            Number of records deleted.

        Raises:
            ValueError: If *filter_dict* is empty.
            RuntimeError: If the operation fails.
        """
        if not filter_dict:
            raise ValueError("filter_dict cannot be empty")

        try:
            where = self._build_where_clause(filter_dict)
            # Query matching IDs first
            results = self.collection.get(where=where, include=[])
            matching_ids = results.get("ids", [])

            if not matching_ids:
                logger.debug(f"delete_by_metadata: no records matched {filter_dict}")
                return 0

            self.collection.delete(ids=matching_ids)
            logger.info(
                f"delete_by_metadata: deleted {len(matching_ids)} records "
                f"matching {filter_dict}"
            )
            return len(matching_ids)
        except Exception as e:
            raise RuntimeError(
                f"Failed to delete by metadata {filter_dict}: {e}"
            ) from e
    
    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize metadata to ensure ChromaDB compatibility.
        
        ChromaDB requires metadata values to be str, int, float, or bool.
        This method converts or filters out incompatible types.
        
        Args:
            metadata: Raw metadata dict.
        
        Returns:
            Sanitized metadata dict.
        """
        sanitized = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif value is None:
                # Skip None values
                continue
            elif isinstance(value, (list, tuple)):
                # Convert to comma-separated string
                sanitized[key] = ",".join(str(v) for v in value)
            else:
                # Convert to string as fallback
                sanitized[key] = str(value)
        
        return sanitized
    
    def _build_where_clause(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Build ChromaDB where clause from filters.
        
        Converts standard filter dict to ChromaDB's query format.
        
        Args:
            filters: Standard filter dict (e.g., {'source': 'doc1.pdf'}).
        
        Returns:
            ChromaDB where clause dict.
        
        Note:
            ChromaDB supports operators like $eq, $ne, $gt, $lt, $in, etc.
            For simplicity, we currently support only exact equality matches.
            Future enhancement: support complex filters.
        """
        # Simple implementation: exact equality matches only
        # For complex filters (e.g., {'score': {'$gt': 0.5}}), extend this method
        where = {}
        for key, value in filters.items():
            if isinstance(value, dict):
                # Already in ChromaDB operator format (e.g., {'$eq': 'value'})
                where[key] = value
            else:
                # Simple equality
                where[key] = value
        
        return where
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the current collection.
        
        Returns:
            Dict containing collection statistics:
                - count: Number of records in collection
                - name: Collection name
                - metadata: Collection metadata
        """
        return {
            'count': self.collection.count(),
            'name': self.collection_name,
            'metadata': self.collection.metadata
        }

    def _load_collection_id(self) -> Optional[str]:
        """Resolve the underlying Chroma collection UUID from SQLite."""
        if not self.sqlite_db_path.exists():
            return None

        try:
            with sqlite3.connect(str(self.sqlite_db_path)) as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT id FROM collections WHERE name = ? LIMIT 1",
                    (self.collection_name,),
                )
                row = cur.fetchone()
        except sqlite3.DatabaseError as exc:
            logger.warning(
                "Failed to resolve collection id for '%s': %s",
                self.collection_name,
                exc,
            )
            return None

        return str(row[0]) if row else None

    @staticmethod
    def _build_queue_topic(collection_id: Optional[str]) -> Optional[str]:
        if not collection_id:
            return None
        return f"persistent://default/default/{collection_id}"
    
    def get_by_ids(
        self,
        ids: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Retrieve records by their IDs from ChromaDB.
        
        This method is used by SparseRetriever to fetch text and metadata
        for chunks that were matched by BM25 search.
        
        Args:
            ids: List of record IDs to retrieve.
            trace: Optional TraceContext for observability.
            **kwargs: Provider-specific parameters (unused for Chroma).
        
        Returns:
            List of records in the same order as input ids.
            Each record contains:
                - 'id': Record identifier
                - 'text': The stored text content
                - 'metadata': Associated metadata
            If an ID is not found, an empty dict is returned for that position.
        
        Raises:
            ValueError: If ids list is empty.
            RuntimeError: If the retrieval operation fails.
        """
        if not ids:
            raise ValueError("IDs list cannot be empty")
        
        # Ensure all IDs are strings
        str_ids = [str(id_) for id_ in ids]
        
        try:
            # ChromaDB's get method retrieves records by IDs
            results = self.collection.get(
                ids=str_ids,
                include=["metadatas", "documents"]
            )
        except Exception as e:
            fallback_records = self._get_by_ids_via_sqlite(str_ids)
            if any(fallback_records):
                logger.warning(
                    "ChromaDB get_by_ids failed for collection '%s', using SQLite fallback: %s",
                    self.collection_name,
                    e,
                )
                return fallback_records
            raise RuntimeError(
                f"Failed to get records by IDs from ChromaDB: {e}"
            ) from e
        
        # Build a mapping from ID to result for O(1) lookup
        id_to_result: Dict[str, Dict[str, Any]] = {}
        
        if results and results.get('ids'):
            result_ids = results['ids']
            documents = results.get('documents', [None] * len(result_ids))
            metadatas = results.get('metadatas', [{}] * len(result_ids))
            
            for i, record_id in enumerate(result_ids):
                id_to_result[record_id] = {
                    'id': record_id,
                    'text': documents[i] if documents and documents[i] else '',
                    'metadata': metadatas[i] if metadatas and metadatas[i] else {}
                }
        
        # Return results in the same order as input ids
        output = []
        for id_ in str_ids:
            if id_ in id_to_result:
                output.append(id_to_result[id_])
            else:
                # ID not found, return empty dict
                output.append({})
        
        logger.debug(f"Retrieved {len([r for r in output if r])} of {len(ids)} records by IDs")
        return output

    def get_by_metadata(
        self,
        filter_dict: Dict[str, Any],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Retrieve records matching exact metadata filters."""
        if not filter_dict:
            raise ValueError("filter_dict cannot be empty")

        try:
            results = self.collection.get(
                where=self._build_where_clause(filter_dict),
                include=["metadatas", "documents"],
            )
        except Exception as e:
            fallback_records = self._get_by_metadata_via_sqlite(filter_dict)
            if fallback_records:
                logger.warning(
                    "ChromaDB get_by_metadata failed for collection '%s', using SQLite fallback: %s",
                    self.collection_name,
                    e,
                )
                return fallback_records
            raise RuntimeError(
                f"Failed to get records by metadata from ChromaDB: {e}"
            ) from e

        output: List[Dict[str, Any]] = []
        ids = results.get("ids", []) if results else []
        documents = results.get("documents", []) if results else []
        metadatas = results.get("metadatas", []) if results else []

        for i, record_id in enumerate(ids):
            output.append({
                "id": record_id,
                "text": documents[i] if documents and documents[i] else "",
                "metadata": metadatas[i] if metadatas and metadatas[i] else {},
            })

        return output

    def _get_by_ids_via_sqlite(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Fallback raw SQLite lookup for collections that Chroma cannot read."""
        if not ids or not self.sqlite_db_path.exists():
            return [{} for _ in ids]

        placeholders = ",".join("?" for _ in ids)
        sql = f"""
            SELECT
                e.embedding_id,
                m.key,
                m.string_value,
                m.int_value,
                m.float_value,
                m.bool_value
            FROM embeddings e
            JOIN embedding_metadata m ON m.id = e.id
            WHERE e.embedding_id IN ({placeholders})
            ORDER BY e.id, m.key
        """

        aggregated: Dict[str, Dict[str, Any]] = {chunk_id: {} for chunk_id in ids}
        with sqlite3.connect(str(self.sqlite_db_path)) as conn:
            cur = conn.cursor()
            cur.execute(sql, ids)
            for chunk_id, key, str_value, int_value, float_value, bool_value in cur.fetchall():
                metadata = aggregated.setdefault(chunk_id, {})
                metadata[key] = self._coalesce_sqlite_metadata_value(
                    str_value=str_value,
                    int_value=int_value,
                    float_value=float_value,
                    bool_value=bool_value,
                )

        records: List[Dict[str, Any]] = []
        for chunk_id in ids:
            metadata = aggregated.get(chunk_id) or {}
            if not metadata:
                records.append({})
                continue

            text = str(
                metadata.get("text")
                or metadata.get("chroma:document")
                or ""
            )
            clean_metadata = {
                key: value
                for key, value in metadata.items()
                if key != "chroma:document"
            }
            records.append(
                {
                    "id": chunk_id,
                    "text": text,
                    "metadata": clean_metadata,
                }
            )

        return records

    def _query_via_sqlite_queue(
        self,
        *,
        vector: List[float],
        top_k: int,
        filters: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Fallback dense retrieval from Chroma's embeddings_queue table."""
        if not self.sqlite_db_path.exists() or not self._queue_topic:
            return []

        query_norm = math.sqrt(sum(float(value) * float(value) for value in vector))
        if query_norm == 0:
            return []

        try:
            with sqlite3.connect(str(self.sqlite_db_path)) as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    SELECT id, vector, metadata
                    FROM embeddings_queue
                    WHERE topic = ? AND vector IS NOT NULL
                    ORDER BY seq_id DESC
                    """,
                    (self._queue_topic,),
                )
                rows = cur.fetchall()
        except sqlite3.DatabaseError as exc:
            logger.warning(
                "Failed to read embeddings_queue fallback for '%s': %s",
                self.collection_name,
                exc,
            )
            return []

        output: List[Dict[str, Any]] = []
        for chunk_id, vector_blob, metadata_json in rows:
            metadata = self._load_queue_metadata(metadata_json)
            if filters and not self._metadata_matches_filters(metadata, filters):
                continue

            candidate_vector = self._decode_float32_blob(vector_blob)
            if not candidate_vector or len(candidate_vector) != len(vector):
                continue

            score = self._cosine_similarity(
                query_vector=vector,
                query_norm=query_norm,
                candidate_vector=candidate_vector,
            )
            if score is None:
                continue

            output.append(
                {
                    "id": str(chunk_id),
                    "score": score,
                    "text": str(metadata.get("text") or metadata.get("chroma:document") or ""),
                    "metadata": metadata,
                }
            )

        output.sort(key=lambda item: item["score"], reverse=True)
        return output[:top_k]

    def _get_by_metadata_via_sqlite(
        self,
        filter_dict: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Fallback raw SQLite metadata scan for exact-match lookups."""
        if not filter_dict or not self.sqlite_db_path.exists():
            return []

        matched_ids: Optional[set[str]] = None
        with sqlite3.connect(str(self.sqlite_db_path)) as conn:
            cur = conn.cursor()
            for key, value in filter_dict.items():
                clause, params = self._build_sqlite_metadata_predicate(key, value)
                cur.execute(
                    f"""
                    SELECT DISTINCT e.embedding_id
                    FROM embeddings e
                    JOIN embedding_metadata m ON m.id = e.id
                    WHERE m.key = ? AND {clause}
                    """,
                    (key, *params),
                )
                current_ids = {row[0] for row in cur.fetchall()}
                matched_ids = current_ids if matched_ids is None else matched_ids & current_ids
                if not matched_ids:
                    return []

        ordered_ids = sorted(matched_ids) if matched_ids else []
        return [
            record
            for record in self._get_by_ids_via_sqlite(ordered_ids)
            if record
        ]

    def _build_sqlite_metadata_predicate(
        self,
        key: str,
        value: Any,
    ) -> tuple[str, tuple[Any, ...]]:
        """Map Python filter values onto raw Chroma SQLite metadata columns."""
        if isinstance(value, bool):
            return "m.bool_value = ?", (1 if value else 0,)
        if isinstance(value, int) and not isinstance(value, bool):
            return "m.int_value = ?", (value,)
        if isinstance(value, float):
            return "m.float_value = ?", (value,)
        return "m.string_value = ?", (str(value),)

    def _coalesce_sqlite_metadata_value(
        self,
        *,
        str_value: Any,
        int_value: Any,
        float_value: Any,
        bool_value: Any,
    ) -> Any:
        """Convert raw SQLite metadata columns back to Python values."""
        if str_value is not None:
            return str_value
        if int_value is not None:
            return int_value
        if float_value is not None:
            return float_value
        if bool_value is not None:
            return bool(bool_value)
        return None

    @staticmethod
    def _decode_float32_blob(vector_blob: bytes) -> Optional[List[float]]:
        """Decode FLOAT32 vector blobs persisted by Chroma into Python floats."""
        if not vector_blob or len(vector_blob) % 4 != 0:
            return None
        try:
            return list(struct.unpack(f"<{len(vector_blob) // 4}f", vector_blob))
        except struct.error:
            return None

    @staticmethod
    def _cosine_similarity(
        *,
        query_vector: List[float],
        query_norm: float,
        candidate_vector: List[float],
    ) -> Optional[float]:
        candidate_norm = math.sqrt(
            sum(float(value) * float(value) for value in candidate_vector)
        )
        if candidate_norm == 0:
            return None

        dot_product = sum(
            float(left) * float(right)
            for left, right in zip(query_vector, candidate_vector)
        )
        cosine = dot_product / (query_norm * candidate_norm)
        cosine = max(-1.0, min(1.0, cosine))
        return max(0.0, (cosine + 1.0) / 2.0)

    @staticmethod
    def _load_queue_metadata(metadata_json: Any) -> Dict[str, Any]:
        if isinstance(metadata_json, dict):
            return metadata_json
        if not isinstance(metadata_json, str) or not metadata_json:
            return {}
        try:
            parsed = json.loads(metadata_json)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _metadata_matches_filters(
        self,
        metadata: Dict[str, Any],
        filters: Dict[str, Any],
    ) -> bool:
        for key, expected_value in filters.items():
            actual_value = metadata.get(key)

            if isinstance(expected_value, dict):
                eq_value = expected_value.get("$eq")
                if eq_value is not None and actual_value != eq_value:
                    return False
                continue

            if actual_value != expected_value:
                return False

        return True
