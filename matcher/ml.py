"""Backwards-compatible re-export of the upgraded hybrid ML engine."""
from ml_service.engine import extract_skills, score_batch, score_match

__all__ = ["extract_skills", "score_batch", "score_match"]
