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
