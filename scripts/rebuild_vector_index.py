"""
rebuild_vector_index.py

Idempotent script to rebuild the BigQuery IVF vector index on document_chunks.
Dynamically calculates optimal num_lists based on current corpus size.

WHEN TO RUN:
  - Weekly scheduled (cron: 0 2 * * 0 — Sundays 2 AM)
  - After any bulk ingestion adding >20% new chunks to the corpus
  - After embedding model migration (5.5) — different vector space must be re-indexed
  - Never run per individual file upload — BigQuery handles new unindexed rows automatically

SAFE TO RUN ANY TIME:
  - Skips gracefully if corpus < 5,000 rows (BigQuery minimum constraint)
  - Uses CREATE OR REPLACE — replaces existing index atomically without downtime
"""

import os
import math
import time
from dotenv import load_dotenv
from google.cloud import bigquery

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROJECT_ID   = os.getenv("GCP_PROJECT_ID", "corded-shift-493318-b5")
DATASET      = os.getenv("BQ_DATASET", "rag_qna_store")
TABLE        = f"{PROJECT_ID}.{DATASET}.document_chunks"
INDEX_NAME   = "rag_embedding_ivf_index"
MIN_ROWS     = 5_000    # BigQuery hard minimum for IVF index creation


def count_embedded_rows(client: bigquery.Client) -> int:
    """Count rows with non-NULL embeddings — low-quality chunks are excluded."""
    query = f"SELECT COUNT(*) AS cnt FROM `{TABLE}` WHERE embedding IS NOT NULL"
    rows  = list(client.query(query).result())
    return rows[0].cnt if rows else 0


def rebuild_index(client: bigquery.Client, num_lists: int) -> None:
    """Recreate the IVF vector index with the recalculated num_lists."""
    query = f"""
        CREATE OR REPLACE VECTOR INDEX `{INDEX_NAME}`
        ON `{TABLE}`(embedding)
        OPTIONS (
            index_type = 'IVF',
            distance_type = 'COSINE',
            ivf_options = '{{"num_lists": {num_lists}}}'
        )
    """
    client.query(query).result()


def main():
    print("=" * 60)
    print("BigQuery Vector Index Rebuild Script")
    print("=" * 60)

    client = bigquery.Client()

    # ------------------------------------------------------------------
    # Step 1 — Count qualifying rows
    # ------------------------------------------------------------------
    print("\n[1/3] Counting embedded rows in document_chunks...")
    row_count = count_embedded_rows(client)
    print(f"      Embedded rows found: {row_count:,}")

    # ------------------------------------------------------------------
    # Step 2 — Guard: skip if below BigQuery minimum
    # ------------------------------------------------------------------
    if row_count < MIN_ROWS:
        print(f"\n[SKIP] Corpus below {MIN_ROWS:,} row minimum (current: {row_count:,} rows).")
        print(       "       VECTOR_SEARCH is using exact full scan — no index needed at this scale.")
        print(       "       Re-run this script once corpus exceeds 5,000 embedded rows.")
        print("\nDone — no changes made.")
        return

    # ------------------------------------------------------------------
    # Step 3 — Calculate optimal num_lists and rebuild
    # ------------------------------------------------------------------
    num_lists = max(1, int(math.sqrt(row_count)))
    print(f"\n[2/3] Calculated num_lists = sqrt({row_count:,}) = {num_lists}")
    print(f"      Rebuilding index '{INDEX_NAME}'...")

    start = time.time()
    rebuild_index(client, num_lists)
    elapsed = round(time.time() - start, 1)

    print(f"\n[3/3] Index rebuilt successfully.")
    print(f"      num_lists : {num_lists}")
    print(f"      Corpus    : {row_count:,} rows")
    print(f"      Time      : {elapsed}s")
    print("\nVerify in BigQuery console:")
    print(f"  SELECT index_name, index_status, last_modified_time")
    print(f"  FROM `{PROJECT_ID}.{DATASET}`.INFORMATION_SCHEMA.VECTOR_INDEXES")
    print(f"  WHERE table_name = 'document_chunks';")


if __name__ == "__main__":
    main()
