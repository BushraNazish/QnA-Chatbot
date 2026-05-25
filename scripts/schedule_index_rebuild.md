# Vector Index Rebuild — Scheduling Runbook

> **v1 Status:** Run `rebuild_vector_index.py` manually for now.
> This runbook documents how to automate it as a weekly Cloud Run Job (v1.5 operational task).

---

## When to Run the Rebuild Script

| Trigger | Action |
|---|---|
| Weekly (automated) | ✅ Rebuild |
| After bulk ingestion adding >20% new chunks | ✅ Rebuild |
| After embedding model migration (5.5) | ✅ Rebuild |
| After every individual file upload | ❌ Never — overkill |

---

## Running Manually (v1)

```powershell
# From project root with venv activated
python scripts/rebuild_vector_index.py
```

Expected output when corpus < 5,000 rows:
```
[SKIP] Corpus below 5,000 row minimum (current: 42 rows).
       VECTOR_SEARCH is using exact full scan — no index needed at this scale.
```

Expected output when corpus >= 5,000 rows:
```
[1/3] Counting embedded rows... 12,500 rows found
[2/3] Calculated num_lists = sqrt(12500) = 111
      Rebuilding index 'rag_embedding_ivf_index'...
[3/3] Index rebuilt. num_lists=111, rows=12,500, time=38.2s
```

---

## Automating with Cloud Run Jobs (v1.5)

### Prerequisites
- Docker installed locally
- gcloud CLI authenticated (`gcloud auth login`)
- Artifact Registry repository created in GCP

### Step 1 — Create a Dockerfile

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "scripts/rebuild_vector_index.py"]
```

### Step 2 — Build and Push to Artifact Registry

```bash
PROJECT=corded-shift-493318-b5
REGION=asia-south1
REPO=rag-qna-repo
IMAGE=$REGION-docker.pkg.dev/$PROJECT/$REPO/index-rebuild:latest

docker build -t $IMAGE .
docker push $IMAGE
```

### Step 3 — Create the Cloud Run Job

```bash
gcloud run jobs create rebuild-vector-index \
  --image=$IMAGE \
  --region=$REGION \
  --service-account=<your-service-account>@$PROJECT.iam.gserviceaccount.com \
  --set-env-vars="GCP_PROJECT_ID=$PROJECT,BQ_DATASET=rag_qna_store"
```

### Step 4 — Schedule with Cloud Scheduler

```bash
gcloud scheduler jobs create http rebuild-vector-index-weekly \
  --location=$REGION \
  --schedule="0 2 * * 0" \
  --uri="https://$REGION-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/$PROJECT/jobs/rebuild-vector-index:run" \
  --http-method=POST \
  --oauth-service-account-email=<your-service-account>@$PROJECT.iam.gserviceaccount.com
```

Cron `0 2 * * 0` = Every Sunday at 2:00 AM.

### Required IAM Roles for Service Account
- `roles/bigquery.dataEditor` — to read row counts and create/replace the index
- `roles/bigquery.jobUser` — to run BigQuery query jobs

---

## Verifying Index Status (Any Time)

Run in BigQuery SQL editor:

```sql
SELECT
  index_name,
  table_name,
  index_status,
  last_modified_time,
  index_type
FROM `corded-shift-493318-b5.rag_qna_store`.INFORMATION_SCHEMA.VECTOR_INDEXES
WHERE table_name = 'document_chunks';
```

| `index_status` | Meaning |
|---|---|
| `ACTIVE` | Index is built and usable by VECTOR_SEARCH |
| `PENDING` | Index creation is in progress |
| No rows returned | No index exists — VECTOR_SEARCH uses exact scan |
