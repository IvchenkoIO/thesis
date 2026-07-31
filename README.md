# Invoice Agent

This repository contains the invoice extraction app used for my thesis experiments. It runs a Flask upload UI on top of a LangGraph pipeline with OCR, document routing, information extraction, validation, optional rerun logic, and JSON/XLSX export.

The Docker setup starts the app, PostgreSQL, MinIO, and a small MinIO setup container that creates the artifact bucket.

## Setup

Requirements:

- Docker with Docker Compose
- OpenAI API key
- Hugging Face access if the checkpoint repositories are private
- enough local disk space for checkpoints and downloaded model caches

The app expects the main `.env` file one directory above this repo:

```text
../.env
```

For example, if the repo is at `D:\thesis\src`, this means:

```text
D:\thesis\.env
```

This is because `docker-compose.yml` reads `../.env`, and `invoice_agent/config.py` also loads the parent `.env`.

## Environment

Example Docker-oriented `.env`:

```env
# OpenAI
OPENAI_API_KEY=your_openai_api_key

# LangSmith, optional
LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=invoice_agent

# PostgreSQL inside Docker
DB_URL=postgresql+psycopg2://invoice_agent:password@postgres:5432/invoice_agent_db
DB_CHECKPOINT_PATH=/app/data/checkpoints.db

# MinIO
MINIO_ENDPOINT_URL=minio:9000
MINIO_PUBLIC_ENDPOINT_URL=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadminpassword
MINIO_BUCKET=doc-artifacts
MINIO_SECURE=false
MINIO_REGION=us-east-1

# Runtime behavior
KEEP_ARTIFACTS=false
RETENTION_SUCCESS_HOURS=6
RETENTION_FAILURE_DAYS=14
DOC_TYPE_INCLUDE_OCR_SUMMARY=false

# Web app
WEB_HOST=0.0.0.0
WEB_PORT=5000
WEB_DEBUG=false

# IE checkpoints
DOCILE_MAIN_CHECKPOINT=/app/checkpoints/layoutlmv3_docile_ours
DOCILE_RERUN_SAME_CHECKPOINT=/app/checkpoints/layoutlmv3_docile_ours
DOCILE_RERUN_DIFF_CHECKPOINT=/app/checkpoints/layoutlmv3_docile_large_ours
SROIE_MAIN_CHECKPOINT=Theivaprakasham/layoutlmv3-finetuned-sroie
SROIE_RERUN_CHECKPOINT=Theivaprakasham/layoutlmv3-finetuned-sroie
```

For Docker, keep `DB_URL` on `postgres:5432`. The exposed host port is `localhost:5433`, but that is only for connecting from the host machine.

## Checkpoints

The two local DocILE checkpoints should be placed here:

```text
invoice_agent/checkpoints/layoutlmv3_docile_ours
invoice_agent/checkpoints/layoutlmv3_docile_large_ours
```

They are mounted into the app container as:

```text
/app/checkpoints
```

The checkpoints are stored on Hugging Face:

- `io1io1io1/layoutlmv3-docile-base-invoice`
- `io1io1io1/layoutlmv3-docile-large-invoice`

Download them into the expected folders:

```powershell
cd D:\thesis\src

huggingface-cli login

huggingface-cli download io1io1io1/layoutlmv3-docile-base-invoice `
  --local-dir invoice_agent/checkpoints/layoutlmv3_docile_ours `
  --local-dir-use-symlinks False

huggingface-cli download io1io1io1/layoutlmv3-docile-large-invoice `
  --local-dir invoice_agent/checkpoints/layoutlmv3_docile_large_ours `
  --local-dir-use-symlinks False
```

The SROIE checkpoint is configured as `Theivaprakasham/layoutlmv3-finetuned-sroie` and is downloaded by Transformers when needed.

Only `.gitkeep` files are committed inside `invoice_agent/checkpoints/`; real model files are ignored.

## Running

From the repo root:

```powershell
cd D:\thesis\src
docker compose up -d --build
```

Then open:

```text
http://localhost:5000
```

MinIO console is available at:

```text
http://localhost:9001
```

## Project Structure

```text
.
|-- Dockerfile
|-- docker-compose.yml
|-- requirements.txt
|-- custom_ft/
|-- data/
|-- invoice_agent/
|   |-- checkpoints/
|   |-- db/
|   |-- eval_data/
|   |-- graph/
|   |-- helper/
|   |-- model/
|   |-- nodes/
|   `-- web/
`-- scripts/
```

Main folders:

- `invoice_agent/web/` - Flask app and templates.
- `invoice_agent/graph/` - LangGraph builders for the app and eval runs.
- `invoice_agent/nodes/` - individual graph steps.
- `invoice_agent/helper/` - OCR, IE, validation, prompt, and eval helpers.
- `invoice_agent/db/` - PostgreSQL and MinIO code.
- `invoice_agent/model/` - OpenAI chat model wrapper.
- `invoice_agent/eval_data/` - small runtime validation metadata; large eval files are not committed.
- `invoice_agent/checkpoints/` - local model checkpoint folders.
- `custom_ft/` - fine-tuning and dataset utilities.
- `scripts/` - offline eval and data-preparation scripts.
- `data/` - local runtime data such as the LangGraph SQLite checkpoint DB.

## Local Development

Docker is the main way I run the app. For local Python work:

```powershell
cd D:\thesis\src
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If running without Docker, use host addresses in `.env`, for example:

```env
DB_URL=postgresql+psycopg2://invoice_agent:password@localhost:5433/invoice_agent_db
DB_CHECKPOINT_PATH=data/checkpoints.db
MINIO_ENDPOINT_URL=localhost:9000
MINIO_PUBLIC_ENDPOINT_URL=localhost:9000
WEB_HOST=127.0.0.1
```

## Evaluation Scripts

The web app does not call these directly, but they are used for the thesis evaluation:

- `scripts/run_eval_batch.py` - run the eval graph over a folder of documents.
- `scripts/prepare_docile_gt.py` - prepare normalized DocILE ground truth.
- `scripts/evaluate_docile_predictions_minio.py` - evaluate predictions stored in MinIO.
- `invoice_agent/helper/eval/` - deterministic metrics and preprocessing.

`invoice_agent/eval_data/common_fields_by_type.json` is kept because the runtime validator loads it. Larger eval inputs/outputs are local only.

## Notes

- First startup can be slow because docTR and Transformers may download model weights.
- If Excel download links do not work, check `MINIO_PUBLIC_ENDPOINT_URL=localhost:9000`.
- If the app cannot connect to the database in Docker, check that `DB_URL` uses `postgres:5432`.
