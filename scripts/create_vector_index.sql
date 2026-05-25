-- =============================================================================
-- create_vector_index.sql
-- One-time SQL to create the IVF vector index on document_chunks.
--
-- PREREQUISITES:
--   - document_chunks must have >= 5,000 rows with non-NULL embeddings
--   - Run rebuild_vector_index.py first to verify row count and calculate num_lists
--
-- HOW TO RUN:
--   Option A: Paste into BigQuery SQL editor in GCP console and click Run
--   Option B: bq query --use_legacy_sql=false < scripts/create_vector_index.sql
--
-- SAFE TO RE-RUN: CREATE OR REPLACE replaces the existing index atomically.
-- =============================================================================

CREATE OR REPLACE VECTOR INDEX rag_embedding_ivf_index
ON `corded-shift-493318-b5.rag_qna_store.document_chunks`(embedding)
OPTIONS (
  index_type = 'IVF',
  distance_type = 'COSINE',          -- consistent with L2-normalized embeddings (5.2)
  ivf_options = '{"num_lists": 100}' -- placeholder: recalculated dynamically by rebuild_vector_index.py
);

-- =============================================================================
-- VERIFY INDEX STATUS after creation:
-- =============================================================================
-- SELECT index_name, table_name, index_status, last_modified_time
-- FROM `corded-shift-493318-b5.rag_qna_store`.INFORMATION_SCHEMA.VECTOR_INDEXES
-- WHERE table_name = 'document_chunks';
