# JobMatch AI v2 — Django + Flask Hybrid ML Microservice

A full-stack resume-to-job matching platform built with a **Django REST backend** and a **decoupled Flask ML inference microservice**. Upload a PDF/DOCX/TXT resume or paste skills to score against open roles or any custom job description, with explainable sub-scores and skill-gap recommendations.

## System Architecture

```mermaid
flowchart LR
    UI["HTML / CSS / JS Frontend"] -->|REST API / Multipart Upload| DJ["Django + DRF Backend (:8000)"]
    DJ -->|ORM Persistence| DB[(SQLite / PostgreSQL)]
    DJ -->|PDF / DOCX Parser| RP["Resume Parser"]
    DJ -->|HTTP POST /api/v1/match| FL["Flask ML Microservice (:5001)"]
    FL -->|Hybrid Scoring + LRU Cache| ML["TF-IDF + LSA Semantic + Skill Taxonomy"]
    DJ -.->|Automatic Fallback on Timeout| ML
```

## Key Features
- **Decoupled Microservice Architecture:** Django handles web UI, file parsing, job management, and match history persistence; Flask serves ML inference over RESTful JSON endpoints with `X-Response-Time-Ms` telemetry and SHA-256 LRU caching.
- **Hybrid NLP Scoring Engine:** Blends corpus-level **TF-IDF cosine similarity (40%)**, **char-ngram + TruncatedSVD LSA semantic similarity (25%)**, and **canonicalized skill coverage (35%)** across 50+ normalized skills & aliases (`DRF` → `django rest framework`, `sklearn` → `scikit-learn`, `Postgres` → `postgresql`).
- **Resume File Upload + Custom JD Mode:** Parse `.pdf`, `.docx`, and `.txt` resumes (up to 5 MB) and score against either all database roles or a custom pasted job description.
- **Resilient Fault Tolerance:** If the Flask microservice is temporarily unreachable, Django degrades gracefully to local scoring and surfaces the active engine mode in `/api/health/`.

## Run Locally (Windows PowerShell)

### 1. Setup Environment
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py seed_jobs
```

### 2. Start Both Services (Two Terminals)
**Terminal 1 — Flask ML Microservice:**
```powershell
python -m ml_service.app
```
**Terminal 2 — Django Web Backend:**
```powershell
python manage.py runserver
```
Open `http://127.0.0.1:8000/` — the header status pill will turn green (`Flask ML API: Connected`).

### Or Run via Docker Compose
```bash
docker compose up --build
```

## REST API Endpoints

### Django Backend (`:8000`)
- `GET /api/health/` — Django + Flask ML microservice connectivity status
- `GET /api/jobs/` & `POST /api/jobs/` — List or add job listings
- `POST /api/match/` — Match resume text or uploaded `resume_file` against seeded jobs or `custom_jd`
- `GET /api/history/` — Recent persisted match evaluations

### Flask ML Microservice (`:5001`)
- `GET /health` — Model version & tracked skill count
- `POST /api/v1/match` — Batch-score resume against multiple jobs
- `POST /api/v1/score` — Score a single `(resume_text, job_description)` pair

#### Example `curl`
```bash
curl -X POST http://127.0.0.1:8000/api/match/ \
  -H "Content-Type: application/json" \
  -d '{"resume_text": "Python, Django, Flask, REST APIs, scikit-learn, pandas, PostgreSQL, HTML, CSS, Git"}'
```

## Run Automated Tests
```powershell
pytest -v
```
## Benchmarks

Measured via `benchmark_jobmatch.py` scoring 8 roles per request against the Flask ML microservice:

| Metric | Local Flask (`40 runs`) | Live Render Free Tier (`20 runs`) |
| :--- | :---: | :---: |
| Server Inference p50 (Cold → Warm) | 15.71 ms → 0.11 ms | 215.80 ms → 0.08 ms |
| Server Inference p95 (Cold → Warm) | 19.50 ms → 0.17 ms | 315.80 ms → 10.60 ms |
| End-to-End HTTP p50 (Cold → Warm) | 31.25 ms → 15.04 ms | 531.13 ms → 363.21 ms |
| End-to-End HTTP p95 (Cold → Warm) | 46.53 ms → 28.92 ms | 754.56 ms → 433.55 ms |
| Warm Cache Hit Rate | 100.0% | 95.0%* |
| Top-1 Ranking Accuracy (12 labeled resumes) | 100.0% (MRR: 1.0) | 100.0% (MRR: 1.0) |

*\*Render runs 2 Gunicorn workers with per-process LRU caches, resulting in 1 cold miss when traffic first hits the second worker. Moving cache state to Redis is the planned next step for multi-worker horizontal scaling.*