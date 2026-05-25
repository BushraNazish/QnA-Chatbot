import os
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from google.cloud import bigquery
from src.interfaces.vector_store import VectorStoreProvider
from src.domain.entities import DocumentChunk


class BigQueryVectorStore(VectorStoreProvider):
    def __init__(self):
        self.client = bigquery.Client()
        self.project = os.getenv("GCP_PROJECT_ID", "corded-shift-493318-b5")
        self.dataset = os.getenv("BQ_DATASET", "rag_qna_store")
        self._chunks_table = f"{self.project}.{self.dataset}.document_chunks"
        self._jobs_table = f"{self.project}.{self.dataset}.ingestion_jobs"

    # ------------------------------------------------------------------
    # Flat-mapper: DocumentChunk (nested Python) → BigQuery row dict
    # ------------------------------------------------------------------
    @staticmethod
    def _chunk_to_row(chunk: DocumentChunk) -> dict:
        m = chunk.metadata
        return {
            # Chunk-level
            "chunk_id":          m.chunk_id,
            "document_id":       m.document_id,
            "session_id":        m.session_id,
            "seq_no":            m.seq_no,
            "image_index":       m.image_index,
            "section_title":     m.section_title,
            "subsection_title":  m.subsection_title,
            "chunk_type":        m.chunk_type,
            "token_count":       m.token_count,
            "is_low_quality":    m.is_low_quality,
            "embedding_model":   m.embedding_model,
            "embedding_version": m.embedding_version,
            # Payload
            "chunk_text":        chunk.chunk_text,
            "table_json":        chunk.table_json,
            # Embedding — None for low-quality chunks (stored as NULL in BQ)
            "embedding":         chunk.embedding,
            # Document-level fields (denormalized onto every row for query efficiency)
            "document_name":     None,   # populated by caller if DocumentInfo is available
            "document_type":     None,
            "upload_timestamp":  datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------
    # 5.3 — store_chunks
    # ------------------------------------------------------------------
    def store_chunks(self, chunks: List[DocumentChunk]) -> None:
        """
        Flattens DocumentChunk objects and bulk-inserts them into BigQuery
        using a Load Job — commits directly to permanent storage.

        Unlike streaming insert (insert_rows_json), a load job is immediately
        visible in the BigQuery table preview and is not subject to the
        streaming buffer delay (~90s).

        Low-quality chunks (embedding=None) are stored with embedding=[]
        (empty array) — kept for audit, excluded from VECTOR_SEARCH by the
        'embedding IS NOT NULL' filter in search_chunks().
        """
        if not chunks:
            return

        rows = [self._chunk_to_row(c) for c in chunks]

        # REPEATED fields cannot be null in BigQuery load jobs — convert None to []
        # embedding: None for low-quality chunks
        for row in rows:
            if row.get("embedding") is None:
                row["embedding"] = []

        job_config = bigquery.LoadJobConfig(
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )

        load_job = self.client.load_table_from_json(
            rows, self._chunks_table, job_config=job_config
        )
        load_job.result()  # Blocks until complete — data is in permanent storage

        if load_job.errors:
            raise RuntimeError(f"BigQuery load job errors: {load_job.errors}")

    # ------------------------------------------------------------------
    # Job lifecycle management
    # ------------------------------------------------------------------
    def store_job(
        self,
        document_id: str,
        session_id: str,
        file_hash: str,
        user_id: str = "",
        file_name: str = "",
        model: str = "",
        embedding_provider: str = "",
    ) -> None:
        """
        Creates the initial ingestion_jobs row at upload time using DML INSERT.
        Uses DML (not streaming insert) so the row is immediately committed to
        permanent BigQuery storage — allowing update_job_status() to UPDATE it
        right away without streaming buffer conflicts.
        Stores user_id, file_name, model, and embedding_provider for upload
        tracking and auditing.
        """
        query = f"""
            INSERT INTO `{self._jobs_table}`
            (document_id, session_id, file_hash, user_id, file_name, model,
             embedding_provider, status, error_message, created_at, updated_at)
            VALUES (
                @document_id,
                @session_id,
                @file_hash,
                @user_id,
                @file_name,
                @model,
                @embedding_provider,
                'pending',
                NULL,
                CURRENT_TIMESTAMP(),
                CURRENT_TIMESTAMP()
            )
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("document_id",        "STRING", document_id),
                bigquery.ScalarQueryParameter("session_id",         "STRING", session_id),
                bigquery.ScalarQueryParameter("file_hash",          "STRING", file_hash),
                bigquery.ScalarQueryParameter("user_id",            "STRING", user_id),
                bigquery.ScalarQueryParameter("file_name",          "STRING", file_name),
                bigquery.ScalarQueryParameter("model",              "STRING", model),
                bigquery.ScalarQueryParameter("embedding_provider", "STRING", embedding_provider),
            ]
        )
        self.client.query(query, job_config=job_config).result()

    def update_job_status(
        self,
        document_id: str,
        status: str,
        error_message: Optional[str] = None
    ) -> None:
        """
        Updates status on an existing ingestion_jobs row.
        Uses DML UPDATE — safe for partitioned tables.
        """
        query = f"""
            UPDATE `{self._jobs_table}`
            SET status = @status,
                error_message = @error_message,
                updated_at = CURRENT_TIMESTAMP()
            WHERE document_id = @document_id
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("status", "STRING", status),
                bigquery.ScalarQueryParameter("error_message", "STRING", error_message),
                bigquery.ScalarQueryParameter("document_id", "STRING", document_id),
            ]
        )
        self.client.query(query, job_config=job_config).result()

    def get_job_status(self, session_id: str) -> str:
        """Returns aggregated job status string for a session batch, or 'not_found'."""
        query = f"""
            SELECT status
            FROM `{self._jobs_table}`
            WHERE session_id = @session_id
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("session_id", "STRING", session_id),
            ]
        )
        rows = list(self.client.query(query, job_config=job_config).result())
        
        if not rows:
            return "not_found"
            
        statuses = [r.status for r in rows]
        if "failed" in statuses:
            return "failed"
        if "pending" in statuses:
            return "pending"
        return "completed"

    def get_job(self, session_id: str) -> Optional[dict]:
        """
        Returns the ingestion_jobs row(s) abstract representation for a session_id.
        Aggregates statuses to prevent race-conditions in multi-file uploads.
        """
        query = f"""
            SELECT session_id, status, file_name, model, embedding_provider
            FROM `{self._jobs_table}`
            WHERE session_id = @session_id
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("session_id", "STRING", session_id),
            ]
        )
        rows = list(self.client.query(query, job_config=job_config).result())
        
        if not rows:
            return None
            
        statuses = [r.status for r in rows]
        agg_status = "completed"
        if "failed" in statuses:
            agg_status = "failed"
        elif "pending" in statuses:
            agg_status = "pending"
            
        # We can just return the first row's embedding_provider/model
        # because the entire session batch MUST use the same LLM configuration.
        first_row = dict(rows[0])
        first_row["status"] = agg_status
        return first_row

    def is_document_duplicate(self, file_hash: str) -> bool:
        """
        Checks ingestion_jobs for a matching file_hash with non-failed status.
        Prevents re-ingesting identical file content.
        """
        query = f"""
            SELECT COUNT(*) AS cnt
            FROM `{self._jobs_table}`
            WHERE file_hash = @file_hash
              AND status != 'failed'
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("file_hash", "STRING", file_hash),
            ]
        )
        rows = list(self.client.query(query, job_config=job_config).result())
        return rows[0].cnt > 0 if rows else False

    # ------------------------------------------------------------------
    # 5.5 — Version-scoped vector search (called by Part 6 retrieval runner)
    # ------------------------------------------------------------------
    def search_chunks(
        self,
        query_vector: List[float],
        session_id: str,
        top_k: int = 20,
        embedding_version: str = "v1",
    ) -> List[Dict[str, Any]]:
        """
        Runs VECTOR_SEARCH on document_chunks scoped to the given embedding_version.

        Version scoping is MANDATORY — mixing vectors from different embedding models
        in the same search produces meaningless similarity scores.

        embedding_version is passed explicitly by the caller (derived from the
        document's ingestion_jobs.embedding_provider field) so each query always
        searches the correct vector space for that document.

        Returns a list of dicts with all fields needed by the Part 6 RAG runner:
        chunk_text, chunk_id, document_id, document_name, section_title,
        chunk_type, table_json, image_index, and similarity distance.
        """
        query = f"""
            SELECT
                base.chunk_id,
                base.document_id,
                base.document_name,
                base.chunk_text,
                base.chunk_type,
                base.table_json,
                base.image_index,
                base.section_title,
                base.subsection_title,
                base.seq_no,
                base.token_count,
                distance
            FROM VECTOR_SEARCH(
                (
                    SELECT *
                    FROM `{self._chunks_table}`
                    WHERE embedding_version = @version
                      AND session_id = @session_id
                      AND embedding IS NOT NULL
                ),
                'embedding',
                (SELECT @query_vector AS embedding),
                top_k => @top_k,
                distance_type => 'COSINE'
            )
            ORDER BY distance ASC
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("version",      "STRING", embedding_version),
                bigquery.ScalarQueryParameter("session_id",   "STRING", session_id),
                bigquery.ScalarQueryParameter("top_k",        "INT64",  top_k),
                bigquery.ArrayQueryParameter("query_vector",  "FLOAT64", query_vector),
            ]
        )
        rows = list(self.client.query(query, job_config=job_config).result())
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Session History management
    # ------------------------------------------------------------------
    def store_session_turn(
        self,
        session_id: str,
        turn: int,
        role: str,
        content: str,
        model_provider: Optional[str] = None,
        cost_usd: float = 0.0
    ) -> None:
        """
        Stores a single conversation turn in defined session_history table.
        """
        table_ref = f"{self.project}.{self.dataset}.session_history"
        query = f"""
            INSERT INTO `{table_ref}`
            (session_id, turn, role, content, timestamp, model_provider, cost_usd)
            VALUES (
                @session_id,
                @turn,
                @role,
                @content,
                CURRENT_TIMESTAMP(),
                @model_provider,
                @cost_usd
            )
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("session_id", "STRING", session_id),
                bigquery.ScalarQueryParameter("turn", "INTEGER", turn),
                bigquery.ScalarQueryParameter("role", "STRING", role),
                bigquery.ScalarQueryParameter("content", "STRING", content),
                bigquery.ScalarQueryParameter("model_provider", "STRING", model_provider),
                bigquery.ScalarQueryParameter("cost_usd", "FLOAT64", cost_usd),
            ]
        )
        self.client.query(query, job_config=job_config).result()

    def get_session_history(self, session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Retrieves the conversational history for a session ordered by timestamp.
        Uses a subquery to fetch the N most recent messages, then orders them chronologically.
        """
        table_ref = f"{self.project}.{self.dataset}.session_history"
        query = f"""
            SELECT * FROM (
                SELECT session_id, turn, role, content, timestamp, model_provider, cost_usd
                FROM `{table_ref}`
                WHERE session_id = @session_id
                ORDER BY timestamp DESC
                LIMIT @limit
            )
            ORDER BY timestamp ASC
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("session_id", "STRING", session_id),
                bigquery.ScalarQueryParameter("limit", "INTEGER", limit),
            ]
        )
        rows = list(self.client.query(query, job_config=job_config).result())
        return [dict(row) for row in rows]
