import os
from dotenv import load_dotenv
from google.cloud import bigquery
from google.api_core.exceptions import NotFound, GoogleAPIError

# Load environment variables
load_dotenv()

# Verify credentials
if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
    raise Exception("GOOGLE_APPLICATION_CREDENTIALS is not set in .env")

credential_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
if not os.path.exists(credential_path):
    raise Exception(f"Credentials file not found at: {credential_path}")

print(f"Using credentials from {credential_path}")

# Initialize client
client = bigquery.Client()
dataset_id = os.environ.get("BQ_DATASET", "rag_qna_store")
project = client.project
dataset_ref = f"{project}.{dataset_id}"

print(f"Using Project: {project}")
print(f"Using Dataset: {dataset_id}")

try:
    client.get_dataset(dataset_ref)
    print(f"Dataset {dataset_id} confirmed to exist.")
except NotFound:
    print(f"Dataset {dataset_id} not found. Please ensure it was created manually in GCP.")
    exit(1)
except GoogleAPIError as e:
    print(f"GCP API error verifying dataset: {e}")
    exit(1)

# Schema for document_chunks
schema_document_chunks = [
    bigquery.SchemaField("chunk_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("document_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("session_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("document_name", "STRING"),
    bigquery.SchemaField("document_type", "STRING"),
    bigquery.SchemaField("upload_timestamp", "TIMESTAMP"),
    bigquery.SchemaField("page_id", "INTEGER", mode="REPEATED"),
    bigquery.SchemaField("seq_no", "INTEGER"),
    bigquery.SchemaField("section_title", "STRING"),
    bigquery.SchemaField("subsection_title", "STRING"),
    bigquery.SchemaField("chunk_type", "STRING"),
    bigquery.SchemaField("chunk_text", "STRING"),
    bigquery.SchemaField("token_count", "INTEGER"),
    bigquery.SchemaField("is_low_quality", "BOOLEAN"),
    bigquery.SchemaField("embedding_model", "STRING"),
    bigquery.SchemaField("embedding_version", "STRING"),
    bigquery.SchemaField("embedding", "FLOAT64", mode="REPEATED"),
    bigquery.SchemaField("image_index", "INTEGER"),       # Step 3.4 — image spatial tracking
    bigquery.SchemaField("table_json", "STRING"),         # Step 3.3 — dual-format table representation
]

# Schema for ingestion_jobs
schema_ingestion_jobs = [
    bigquery.SchemaField("document_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("session_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("file_hash", "STRING", mode="REQUIRED"),           # SHA-256 for duplicate detection
    bigquery.SchemaField("user_id", "STRING"),             # Who uploaded the document
    bigquery.SchemaField("file_name", "STRING"),           # Original file name
    bigquery.SchemaField("model", "STRING"),               # LLM model preference set at upload
    bigquery.SchemaField("embedding_provider", "STRING"),  # Embedding provider: 'google' or 'openai'
    bigquery.SchemaField("status", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("error_message", "STRING"),
    bigquery.SchemaField("created_at", "TIMESTAMP", mode="REQUIRED"),
    bigquery.SchemaField("updated_at", "TIMESTAMP", mode="REQUIRED"),
]

# Schema for session_history
schema_session_history = [
    bigquery.SchemaField("session_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("turn", "INTEGER", mode="REQUIRED"),
    bigquery.SchemaField("role", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("content", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
    bigquery.SchemaField("model_provider", "STRING"),
    bigquery.SchemaField("cost_usd", "FLOAT64"),
    bigquery.SchemaField("prompt_version", "STRING"),
]

tables_to_create = [
    ("document_chunks", schema_document_chunks, "upload_timestamp"),
    ("ingestion_jobs", schema_ingestion_jobs, "created_at"),
    ("session_history", schema_session_history, "timestamp"),
]

for table_id, schema, time_partitioning_field in tables_to_create:
    table_ref = f"{dataset_ref}.{table_id}"
    try:
        client.get_table(table_ref)
        print(f"Table {table_id} already exists. Skipping.")
    except NotFound:
        print(f"Creating table {table_id}...")
        table = bigquery.Table(table_ref, schema=schema)
        # Use time partitioning as specified in plan
        if time_partitioning_field:
             table.time_partitioning = bigquery.TimePartitioning(
                 type_=bigquery.TimePartitioningType.DAY,
                 field=time_partitioning_field
             )   
        # Clustering for document chunks
        if table_id == "document_chunks":
             table.clustering_fields = ["document_id", "embedding_version"]
             
        try:
            table = client.create_table(table)
            print(f"SUCCESS: Created table {table.project}.{table.dataset_id}.{table.table_id}")
        except GoogleAPIError as create_error:
            print(f"FAILED to create table {table_id}: {create_error}")
    except GoogleAPIError as check_error:
        print(f"GCP API error checking table {table_id}: {check_error}")

print("BigQuery schema layout complete.")
