"""HTTP client connecting Django to the decoupled Flask ML Inference Microservice.

Automatically falls back to local `ml_service.engine` execution if the Flask
service is not running or times out, ensuring resilient API responses.
"""
from __future__ import annotations

import logging
from typing import Any

import requests
from django.conf import settings

from ml_service.engine import MODEL_VERSION, score_batch

logger = logging.getLogger(__name__)

def _get_ml_base_url() -> str:
    raw = (getattr(settings, "ML_SERVICE_URL", "") or "").strip().rstrip("/")
    if not raw:
        return ""
    if not raw.startswith(("http://", "https://")):
        return f"http://{raw}"
    return raw


def check_ml_service_health() -> dict[str, Any]:
    """Ping the Flask ML microservice `/health` endpoint."""
    base_url = _get_ml_base_url()
    timeout = min(float(getattr(settings, "ML_SERVICE_TIMEOUT", 5.0)), 2.5)

    if not base_url:
        return {"connected": False, "mode": "local_fallback", "model_version": MODEL_VERSION}

    try:
        resp = requests.get(f"{base_url}/health", timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            return {
                "connected": True,
                "mode": "flask_microservice",
                "service": data.get("service", "jobmatch-ml-flask-api"),
                "model_version": data.get("model_version", MODEL_VERSION),
                "tracked_skills": data.get("tracked_skills"),
            }
    except requests.RequestException as exc:
        logger.debug("Flask ML health check failed: %s", exc)

    return {"connected": False, "mode": "local_fallback", "model_version": MODEL_VERSION}


def score_resume_against_jobs(resume_text: str, jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Call Flask `/api/v1/match`, falling back cleanly to local scoring on failure."""
    base_url = _get_ml_base_url()
    timeout = float(getattr(settings, "ML_SERVICE_TIMEOUT", 5.0))

    if base_url:
        try:
            response = requests.post(
                f"{base_url}/api/v1/match",
                json={"resume_text": resume_text, "jobs": jobs},
                timeout=timeout,
            )
            if response.status_code == 200:
                payload = response.json()
                return {
                    "results": payload.get("results", []),
                    "inference_ms": payload.get("inference_ms", 0.0),
                    "cached": payload.get("cached", False),
                    "model_version": payload.get("model_version", MODEL_VERSION),
                    "engine_source": "flask_microservice",
                }
            logger.warning("Flask ML API returned HTTP %s; using local fallback.", response.status_code)
        except requests.RequestException as exc:
            logger.warning("Flask ML API unreachable (%s); using local fallback.", exc)

    local_payload = score_batch(resume_text, jobs)
    return {
        "results": local_payload["results"],
        "inference_ms": local_payload["inference_ms"],
        "cached": local_payload["cached"],
        "model_version": local_payload["model_version"],
        "engine_source": "local_fallback",
    }
