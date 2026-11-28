"""Decoupled Flask ML Inference Microservice for JobMatch AI.

Exposes RESTful endpoints consumed by the Django web backend:
- GET  /health        -> service health & model metadata
- POST /api/v1/match  -> batch-score a resume against multiple job descriptions
- POST /api/v1/score  -> score a single (resume_text, job_description) pair
"""
from __future__ import annotations

import os
import time
from flask import Flask, g, jsonify, request

from ml_service.engine import MODEL_VERSION, SKILL_TAXONOMY, score_batch, score_match

app = Flask(__name__)


@app.before_request
def _start_timer() -> None:
    g.start_time = time.perf_counter()


@app.after_request
def _attach_timing_header(response):
    start = getattr(g, "start_time", None)
    if start is not None:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
    return response


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "service": "jobmatch-ml-flask-api",
        "model_version": MODEL_VERSION,
        "tracked_skills": len(SKILL_TAXONOMY),
    }), 200


@app.post("/api/v1/match")
def match_batch():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be valid JSON."}), 400

    resume_text = payload.get("resume_text")
    jobs = payload.get("jobs")

    if not isinstance(resume_text, str) or len(resume_text.strip()) < 10:
        return jsonify({"error": "resume_text must be a string with at least 10 characters."}), 400

    if not isinstance(jobs, list) or len(jobs) == 0:
        return jsonify({"error": "jobs must be a non-empty list of job objects."}), 400

    for idx, job in enumerate(jobs):
        if not isinstance(job, dict) or not isinstance(job.get("description"), str):
            return jsonify({"error": f"jobs[{idx}] must be an object containing a 'description' string."}), 400

    output = score_batch(resume_text, jobs)
    return jsonify(output), 200


@app.post("/api/v1/score")
def score_single():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be valid JSON."}), 400

    resume_text = payload.get("resume_text")
    job_description = payload.get("job_description")
    job_title = payload.get("job_title", "")

    if not isinstance(resume_text, str) or len(resume_text.strip()) < 10:
        return jsonify({"error": "resume_text must be a string with at least 10 characters."}), 400
    if not isinstance(job_description, str) or len(job_description.strip()) < 10:
        return jsonify({"error": "job_description must be a string with at least 10 characters."}), 400

    result = score_match(resume_text, job_description, job_title=str(job_title))
    return jsonify(result), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", os.environ.get("ML_SERVICE_PORT", "5001")))
    debug = os.environ.get("FLASK_DEBUG", "False").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
