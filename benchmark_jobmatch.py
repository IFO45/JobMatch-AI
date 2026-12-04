#!/usr/bin/env python3
"""Benchmark suite for JobMatch-AI (Flask ML Microservice / Django API / Local Engine).

Measures:
  1. Cold (cache-miss) latency: p50, p95, p99, mean (server inference_ms + HTTP RTT)
  2. Warm (cache-hit) latency & cache speedup ratio
  3. Ranking quality on a labeled evaluation set: Top-1 Accuracy, Top-3 Accuracy, MRR

Usage:
  # Benchmark live Flask ML API (recommended for microservice metrics)
  python benchmark_jobmatch.py --mode flask --url http://127.0.0.1:5001 --runs 40

  # Benchmark live Django end-to-end API (includes ORM + HTTP hop to Flask)
  python benchmark_jobmatch.py --mode django --url http://127.0.0.1:8000 --runs 30

  # Benchmark local ml_service.engine directly (no server required)
  python benchmark_jobmatch.py --mode local --runs 50
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from typing import Any

import numpy as np
import requests


# Matches the 8 roles seeded by `python manage.py seed_jobs`
SAMPLE_JOBS: list[dict[str, Any]] = [
    {
        "id": 1,
        "title": "Python & ML Development Intern",
        "company": "Diffzene",
        "description": (
            "Design and implement web application features using Python, Django, Flask, HTML, and CSS. "
            "Build and maintain RESTful APIs connecting microservices, integrate machine learning models "
            "(scikit-learn, pandas, numpy) into production backends, and assist with debugging and troubleshooting."
        ),
    },
    {
        "id": 2,
        "title": "Junior Backend Engineer (Python)",
        "company": "TechNova Systems",
        "description": (
            "Develop scalable backend services using Python, Flask, FastAPI, and Django REST Framework. "
            "Design PostgreSQL schemas, optimize SQL queries, containerize services with Docker, and write "
            "automated pytest unit tests on Linux."
        ),
    },
    {
        "id": 3,
        "title": "Machine Learning Intern",
        "company": "DataNest Analytics",
        "description": (
            "Build end-to-end machine learning pipelines using Python, scikit-learn, XGBoost, pandas, and numpy. "
            "Perform feature engineering, NLP text classification, model evaluation, and expose inference endpoints via REST APIs."
        ),
    },
    {
        "id": 4,
        "title": "Applied AI / GenAI Engineer Intern",
        "company": "SynthFlow AI",
        "description": (
            "Develop LLM and RAG workflows using Python, FastAPI, vector search, NLP, and REST APIs. "
            "Evaluate retrieval accuracy, optimize latency, and deploy containerized AI services with Docker and Git."
        ),
    },
    {
        "id": 5,
        "title": "Full Stack Developer Intern",
        "company": "BrightLabs",
        "description": (
            "Collaborate with engineers to build responsive web apps with HTML, CSS, JavaScript, React, "
            "Python, Django, REST APIs, and SQL databases. Use Git and CI/CD workflows for clean deployments."
        ),
    },
    {
        "id": 6,
        "title": "Data Analyst Intern",
        "company": "MetricPulse",
        "description": (
            "Analyze product and business datasets using SQL, Python, pandas, numpy, and data visualization tools "
            "(Matplotlib, Seaborn, Power BI). Communicate actionable findings to product teams."
        ),
    },
    {
        "id": 7,
        "title": "DevOps & Cloud Intern",
        "company": "CloudBridge",
        "description": (
            "Maintain CI/CD pipelines with GitHub Actions, Docker, Kubernetes, Linux shell scripting, and AWS cloud infrastructure. "
            "Monitor microservice health, logs, and API reliability."
        ),
    },
    {
        "id": 8,
        "title": "Frontend Developer Intern",
        "company": "PixelWorks Studio",
        "description": (
            "Build clean, accessible user interfaces with HTML, CSS, JavaScript, TypeScript, and React. "
            "Integrate backend REST APIs, debug browser layout issues, and collaborate closely using Git."
        ),
    },
]

# Labeled evaluation set: (candidate_label, expected_job_title, resume_text)
LABELED_RESUMES: list[tuple[str, str, str]] = [
    (
        "Python/Django/Flask ML Candidate",
        "Python & ML Development Intern",
        "B.Tech CS student skilled in Python, Django, Flask, HTML5, CSS3, RESTful APIs, scikit-learn, pandas, and numpy. "
        "Built a full-stack web app integrating a Flask ML microservice with Django and debugged API issues in production.",
    ),
    (
        "Backend API & Postgres Candidate",
        "Junior Backend Engineer (Python)",
        "Backend developer experienced with Python, FastAPI, Flask, DRF, Postgres, SQL query tuning, Docker containers, "
        "Linux administration, and automated unit testing with pytest.",
    ),
    (
        "Tabular ML & NLP Candidate",
        "Machine Learning Intern",
        "Machine learning enthusiast with hands-on experience in Python, sklearn, XGBoost, pandas, numpy, feature engineering, "
        "and NLP text classification pipelines exposed through REST APIs.",
    ),
    (
        "GenAI / RAG Engineer Candidate",
        "Applied AI / GenAI Engineer Intern",
        "Built retrieval-augmented generation (RAG) and LLM applications using Python, FastAPI, NLP vector search, "
        "REST APIs, Docker, and Git with automated latency and retrieval evaluation.",
    ),
    (
        "Full Stack Django + React Candidate",
        "Full Stack Developer Intern",
        "Full-stack web developer proficient in HTML, CSS, JavaScript, React.js, Python, Django, REST APIs, SQL, Git, "
        "and CI/CD deployment workflows for responsive web applications.",
    ),
    (
        "BI & Data Analytics Candidate",
        "Data Analyst Intern",
        "Data analyst skilled in SQL, Python, pandas, numpy, Matplotlib, Seaborn, and Power BI dashboards. "
        "Delivered product analytics reports and communicated business insights to stakeholders.",
    ),
    (
        "Cloud & DevOps Candidate",
        "DevOps & Cloud Intern",
        "Cloud engineering intern experienced with Docker, Kubernetes (k8s), AWS, Linux bash scripting, "
        "GitHub Actions CI/CD pipelines, and microservice health monitoring.",
    ),
    (
        "React & TypeScript Frontend Candidate",
        "Frontend Developer Intern",
        "Frontend developer building accessible UI components with HTML5, CSS3, JavaScript, TypeScript, and React. "
        "Experienced integrating REST APIs, debugging browser layouts, and collaborating via Git.",
    ),
    (
        "Synonym-Heavy Backend Candidate",
        "Junior Backend Engineer (Python)",
        "Built scalable web backends using Python3, Django REST Framework, Fast API, PostgreSQL schemas, "
        "containerization with Docker Compose, Ubuntu Linux, and automated testing.",
    ),
    (
        "Synonym-Heavy GenAI Candidate",
        "Applied AI / GenAI Engineer Intern",
        "Developed generative AI assistants powered by large language models, retrieval augmented generation, "
        "natural language processing, FastAPI endpoints, Docker, and GitHub.",
    ),
    (
        "Web + Applied ML Hybrid Candidate",
        "Python & ML Development Intern",
        "Implemented web application features in Django and Flask with HTML/CSS frontends, RESTful services, "
        "machine learning models in scikit-learn and pandas, plus backend troubleshooting.",
    ),
    (
        "Analytics & Visualization Candidate",
        "Data Analyst Intern",
        "Analyzed customer retention datasets using SQL queries, pandas, numpy, Tableau, and data visualization "
        "charts to communicate clear recommendations to product managers.",
    ),
]


def percentile_summary(samples_ms: list[float]) -> dict[str, float]:
    arr = np.array(samples_ms, dtype=float)
    return {
        "min": round(float(np.min(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def call_scorer(
    mode: str,
    session: requests.Session | None,
    base_url: str,
    resume_text: str,
    jobs: list[dict[str, Any]],
    local_score_batch=None,
) -> tuple[dict[str, Any], float]:
    """Execute one match call and return (response_payload, wall_clock_ms)."""
    t0 = time.perf_counter()
    if mode == "local":
        payload = local_score_batch(resume_text, jobs)
    elif mode == "flask":
        resp = session.post(
            f"{base_url}/api/v1/match",
            json={"resume_text": resume_text, "jobs": jobs},
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
    elif mode == "django":
        resp = session.post(
            f"{base_url}/api/match/",
            json={"resume_text": resume_text},
            timeout=25,
        )
        resp.raise_for_status()
        payload = resp.json()
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return payload, wall_ms


def resolve_ranked_titles(mode: str, payload: dict[str, Any], id_to_title: dict[int, str]) -> list[str]:
    titles: list[str] = []
    for item in payload.get("results", []):
        if mode == "django" and isinstance(item.get("job"), dict):
            titles.append(item["job"].get("title", ""))
        else:
            titles.append(id_to_title.get(item.get("job_id"), ""))
    return titles


def run_benchmark(mode: str, base_url: str, runs: int, warmup: int) -> dict[str, Any]:
    local_score_batch = None
    session = None

    if mode == "local":
        from ml_service.engine import score_batch as _score_batch
        local_score_batch = _score_batch
    else:
        session = requests.Session()
        base_url = base_url.rstrip("/")
        health_path = "/health" if mode == "flask" else "/api/health/"
        health_resp = session.get(f"{base_url}{health_path}", timeout=25)
        health_resp.raise_for_status()

    id_to_title = {j["id"]: j["title"] for j in SAMPLE_JOBS}

    # 1. Warmup (excluded from measured percentiles)
    warmup_resume = LABELED_RESUMES[0][2]
    for i in range(warmup):
        call_scorer(
            mode,
            session,
            base_url,
            f"{warmup_resume} warmup_nonce_{i}",
            SAMPLE_JOBS,
            local_score_batch,
        )

    # 2. Cold (cache-miss) latency benchmark using unique nonces
    cold_wall_ms: list[float] = []
    cold_server_ms: list[float] = []
    for i in range(runs):
        base_resume = LABELED_RESUMES[i % len(LABELED_RESUMES)][2]
        unique_resume = f"{base_resume} [bench_cold_run_{time.time_ns()}_{i}]"
        payload, wall_ms = call_scorer(mode, session, base_url, unique_resume, SAMPLE_JOBS, local_score_batch)
        cold_wall_ms.append(wall_ms)
        if "inference_ms" in payload:
            cold_server_ms.append(float(payload["inference_ms"]))

    # 3. Warm (cache-hit) latency benchmark repeating a fixed resume
    fixed_resume = f"{LABELED_RESUMES[0][2]} [bench_warm_key_{time.time_ns()}]"
    # Prime the cache once
    call_scorer(mode, session, base_url, fixed_resume, SAMPLE_JOBS, local_score_batch)

    warm_wall_ms: list[float] = []
    warm_server_ms: list[float] = []
    cache_hits = 0
    for _ in range(runs):
        payload, wall_ms = call_scorer(mode, session, base_url, fixed_resume, SAMPLE_JOBS, local_score_batch)
        warm_wall_ms.append(wall_ms)
        if "inference_ms" in payload:
            warm_server_ms.append(float(payload["inference_ms"]))
        if payload.get("cached") is True:
            cache_hits += 1

    # 4. Ranking accuracy evaluation on labeled resumes
    top1_correct = 0
    top3_correct = 0
    reciprocal_ranks: list[float] = []
    eval_details: list[dict[str, Any]] = []

    for label, expected_title, resume_text in LABELED_RESUMES:
        payload, _ = call_scorer(mode, session, base_url, resume_text, SAMPLE_JOBS, local_score_batch)
        ranked_titles = resolve_ranked_titles(mode, payload, id_to_title)
        top_pred = ranked_titles[0] if ranked_titles else "N/A"
        top_score = payload["results"][0]["score"] if payload.get("results") else 0.0

        rank = ranked_titles.index(expected_title) + 1 if expected_title in ranked_titles else None
        if rank == 1:
            top1_correct += 1
        if rank is not None and rank <= 3:
            top3_correct += 1
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

        eval_details.append({
            "candidate": label,
            "expected": expected_title,
            "predicted_top1": top_pred,
            "top1_score": top_score,
            "expected_rank": rank,
            "passed_top1": rank == 1,
        })

    n_eval = len(LABELED_RESUMES)
    cold_srv_stats = percentile_summary(cold_server_ms) if cold_server_ms else {}
    warm_srv_stats = percentile_summary(warm_server_ms) if warm_server_ms else {}
    cold_wall_stats = percentile_summary(cold_wall_ms)
    warm_wall_stats = percentile_summary(warm_wall_ms)

    # Speedup calculations
    srv_p50_speedup = (
        round(cold_srv_stats["p50"] / max(warm_srv_stats["p50"], 0.001), 1)
        if cold_srv_stats and warm_srv_stats
        else None
    )
    srv_reduction_pct = (
        round((1.0 - warm_srv_stats["p50"] / max(cold_srv_stats["p50"], 0.001)) * 100.0, 1)
        if cold_srv_stats and warm_srv_stats
        else None
    )
    wall_p50_speedup = round(cold_wall_stats["p50"] / max(warm_wall_stats["p50"], 0.001), 1)
    wall_reduction_pct = round((1.0 - warm_wall_stats["p50"] / max(cold_wall_stats["p50"], 0.001)) * 100.0, 1)

    return {
        "mode": mode,
        "target_url": base_url if mode != "local" else "ml_service.engine.score_batch",
        "runs_per_phase": runs,
        "jobs_per_request": len(SAMPLE_JOBS),
        "cold_server_inference_ms": cold_srv_stats,
        "warm_server_inference_ms": warm_srv_stats,
        "cold_wall_clock_ms": cold_wall_stats,
        "warm_wall_clock_ms": warm_wall_stats,
        "cache_hit_rate_pct": round((cache_hits / runs) * 100.0, 1),
        "cache_speedup": {
            "server_inference_multiplier": srv_p50_speedup,
            "server_inference_reduction_pct": srv_reduction_pct,
            "wall_clock_multiplier": wall_p50_speedup,
            "wall_clock_reduction_pct": wall_reduction_pct,
        },
        "ranking_quality": {
            "labeled_resumes": n_eval,
            "top1_accuracy_pct": round((top1_correct / n_eval) * 100.0, 1),
            "top3_accuracy_pct": round((top3_correct / n_eval) * 100.0, 1),
            "mrr": round(statistics.mean(reciprocal_ranks), 3),
        },
        "eval_details": eval_details,
    }


def print_report(report: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print(f"JobMatch-AI Benchmark Report | Mode: {report['mode'].upper()} ({report['runs_per_phase']} runs)")
    print("=" * 72)

    cs = report["cold_server_inference_ms"]
    ws = report["warm_server_inference_ms"]
    cw = report["cold_wall_clock_ms"]
    ww = report["warm_wall_clock_ms"]
    sp = report["cache_speedup"]
    rq = report["ranking_quality"]

    print("\n### Copy-Paste README Markdown Table\n")
    print("| Metric | Cold (Cache Miss) | Warm (Cache Hit) |")
    print("| :--- | :---: | :---: |")
    if cs and ws:
        print(f"| Server Inference p50 | {cs['p50']} ms | {ws['p50']} ms |")
        print(f"| Server Inference p95 | {cs['p95']} ms | {ws['p95']} ms |")
        print(f"| Server Inference p99 | {cs['p99']} ms | {ws['p99']} ms |")
    print(f"| End-to-End Latency p50 | {cw['p50']} ms | {ww['p50']} ms |")
    print(f"| End-to-End Latency p95 | {cw['p95']} ms | {ww['p95']} ms |")
    print(f"| Cache Hit Rate (Warm Phase) | — | {report['cache_hit_rate_pct']}% |")
    if sp["server_inference_multiplier"] is not None:
        print(
            f"| Cache Speedup (Server p50) | — | {sp['server_inference_multiplier']}x "
            f"({sp['server_inference_reduction_pct']}% faster) |"
        )
    print(
        f"| Cache Speedup (End-to-End p50) | — | {sp['wall_clock_multiplier']}x "
        f"({sp['wall_clock_reduction_pct']}% faster) |"
    )
    print(f"| Top-1 Ranking Accuracy ({rq['labeled_resumes']} resumes) | {rq['top1_accuracy_pct']}% | — |")
    print(f"| Top-3 Ranking Accuracy ({rq['labeled_resumes']} resumes) | {rq['top3_accuracy_pct']}% | — |")
    print(f"| Mean Reciprocal Rank (MRR) | {rq['mrr']} | — |")

    misses = [d for d in report["eval_details"] if not d["passed_top1"]]
    if misses:
        print("\nTop-1 Misses:")
        for m in misses:
            print(
                f"  - {m['candidate']}: expected '{m['expected']}' "
                f"(rank {m['expected_rank']}), got '{m['predicted_top1']}' ({m['top1_score']}%)"
            )
    else:
        print(f"\nAll {rq['labeled_resumes']}/{rq['labeled_resumes']} labeled resumes ranked #1 accurately.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark JobMatch-AI latency, caching, and ranking accuracy.")
    parser.add_argument(
        "--mode",
        choices=["flask", "django", "local"],
        default="flask",
        help="Target to benchmark: 'flask' ML API, 'django' web API, or 'local' engine.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Base URL for flask (default http://127.0.0.1:5001) or django (default http://127.0.0.1:8000).",
    )
    parser.add_argument("--runs", type=int, default=40, help="Number of timed iterations per phase (default: 40).")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup requests before timing (default: 5).")
    parser.add_argument("--json-out", default=None, help="Optional path to save full JSON benchmark report.")
    args = parser.parse_args()

    default_url = "http://127.0.0.1:5001" if args.mode == "flask" else "http://127.0.0.1:8000"
    url = args.url or default_url

    report = run_benchmark(mode=args.mode, base_url=url, runs=args.runs, warmup=args.warmup)
    print_report(report)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
