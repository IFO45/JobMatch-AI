"""Hybrid NLP & skill-gap scoring engine for JobMatch AI.

Combines three explainable signals:
1. Corpus-level TF-IDF cosine similarity (lexical term weighting)
2. Canonicalized character/concept semantic similarity (LSA / char-ngram)
3. Normalized technical & core skill overlap with alias resolution
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_VERSION = "2.0.0-hybrid-tfidf-lsa"

# Canonical skill -> list of aliases/variants matched with strict token boundaries
SKILL_TAXONOMY: dict[str, list[str]] = {
    # Languages
    "python": ["python", "python3"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "java": ["java"],
    "c++": ["c++", "cpp"],
    "sql": ["sql"],
    "html": ["html", "html5"],
    "css": ["css", "css3", "tailwind", "bootstrap"],
    # Backend & APIs
    "django": ["django"],
    "django rest framework": ["django rest framework", "drf"],
    "flask": ["flask"],
    "fastapi": ["fastapi", "fast api"],
    "rest api": ["rest api", "rest apis", "restful api", "restful apis", "restful"],
    "graphql": ["graphql"],
    "node.js": ["node.js", "nodejs", "node js"],
    "express.js": ["express.js", "expressjs", "express"],
    "microservices": ["microservices", "microservice"],
    # Frontend
    "react": ["react", "react.js", "reactjs"],
    "angular": ["angular", "angularjs"],
    "vue.js": ["vue", "vue.js", "vuejs"],
    # Databases & Caching
    "postgresql": ["postgresql", "postgres", "psql"],
    "mysql": ["mysql"],
    "sqlite": ["sqlite", "sqlite3"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    # ML / Data Science / AI
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "nlp": ["nlp", "natural language processing"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "xgboost": ["xgboost"],
    "tensorflow": ["tensorflow", "tf"],
    "pytorch": ["pytorch", "torch"],
    "data analysis": ["data analysis", "data analytics"],
    "data visualization": ["data visualization", "matplotlib", "seaborn", "power bi", "tableau"],
    "feature engineering": ["feature engineering"],
    "llm": ["llm", "llms", "large language model", "large language models", "generative ai", "genai"],
    "rag": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "opencv": ["opencv", "computer vision"],
    # DevOps, Cloud & Engineering Practices
    "git": ["git", "github", "gitlab"],
    "docker": ["docker", "docker compose", "containerization"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "linux": ["linux", "ubuntu", "bash", "shell scripting"],
    "ci/cd": ["ci/cd", "cicd", "github actions", "jenkins"],
    "pytest": ["pytest", "unit testing", "unit tests", "automated testing"],
    "debugging": ["debugging", "troubleshooting", "debug"],
    # Core / Collaboration
    "problem solving": ["problem solving", "problem-solving"],
    "communication": ["communication", "team collaboration", "collaborate"],
    "system design": ["system design", "scalable architecture"],
}

# Precompile regex patterns once at module import for fast inference
_COMPILED_SKILL_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    canonical: [
        re.compile(r"(?<![a-z0-9+#])" + re.escape(alias) + r"(?![a-z0-9+#])", re.IGNORECASE)
        for alias in aliases
    ]
    for canonical, aliases in SKILL_TAXONOMY.items()
}


def extract_skills(text: str) -> list[str]:
    """Extract canonical skill names from raw text using boundary-safe regexes."""
    if not text:
        return []
    found: list[str] = []
    for canonical, patterns in _COMPILED_SKILL_PATTERNS.items():
        if any(p.search(text) for p in patterns):
            found.append(canonical)
    return sorted(found)


def canonicalize_text(text: str) -> str:
    """Normalize text and append canonical skill tokens so aliases align semantically."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    skills = extract_skills(cleaned)
    if skills:
        return f"{cleaned} " + " ".join(skills)
    return cleaned


def _build_recommendation(score: float, missing_skills: list[str]) -> str:
    if not missing_skills:
        if score >= 75:
            return "Strong alignment across both core skills and role context."
        return "Core skills align well; mirror more project impact metrics from the job description."
    top_missing = ", ".join(missing_skills[:3])
    if len(missing_skills) > 3:
        return f"Highlight or build hands-on experience with {top_missing} (+{len(missing_skills) - 3} more)."
    return f"Highlight or add project evidence for: {top_missing}."


def _compute_semantic_similarities(corpus: list[str]) -> np.ndarray:
    """Compute semantic similarity between doc 0 (resume) and docs 1..N (jobs).

    Uses character n-gram TF-IDF (captures stems/morphology) projected with
    TruncatedSVD (LSA) when the corpus has enough documents, falling back to
    direct char-ngram cosine similarity for 1-to-1 comparisons.
    """
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    char_matrix = char_vec.fit_transform(corpus)

    n_docs, n_features = char_matrix.shape
    if n_docs >= 4 and n_features >= 12:
        n_components = min(32, n_docs - 1, n_features - 1)
        if n_components >= 2:
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            reduced = svd.fit_transform(char_matrix)
            sims = cosine_similarity(reduced[0:1], reduced[1:])[0]
            return np.clip(sims, 0.0, 1.0)

    sims = cosine_similarity(char_matrix[0:1], char_matrix[1:])[0]
    return np.clip(sims, 0.0, 1.0)


@lru_cache(maxsize=256)
def _score_batch_cached(cache_key: str, resume_text: str, jobs_json: str) -> tuple[dict[str, Any], ...]:
    jobs: list[dict[str, Any]] = json.loads(jobs_json)
    if not jobs:
        return tuple()

    resume_clean = (resume_text or "").strip()
    resume_skills = set(extract_skills(resume_clean))

    if not resume_clean:
        empty_results = []
        for job in jobs:
            jd_skills = extract_skills(job.get("description", ""))
            empty_results.append({
                "job_id": job.get("id"),
                "score": 0.0,
                "tfidf_score": 0.0,
                "semantic_score": 0.0,
                "skill_score": 0.0,
                "matched_skills": [],
                "missing_skills": jd_skills,
                "recommendation": _build_recommendation(0.0, jd_skills),
            })
        return tuple(empty_results)

    canon_resume = canonicalize_text(resume_clean)
    canon_jobs = [
        canonicalize_text(f"{j.get('title', '')} {j.get('description', '')}")
        for j in jobs
    ]
    corpus = [canon_resume] + canon_jobs

    # 1. Corpus-level word TF-IDF cosine similarity
    try:
        word_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        word_matrix = word_vec.fit_transform(corpus)
        tfidf_sims = np.clip(cosine_similarity(word_matrix[0:1], word_matrix[1:])[0], 0.0, 1.0)
    except ValueError:
        tfidf_sims = np.zeros(len(jobs), dtype=float)

    # 2. Semantic similarity (char-ngram + LSA)
    try:
        semantic_sims = _compute_semantic_similarities(corpus)
    except ValueError:
        semantic_sims = tfidf_sims.copy()

    results: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs):
        jd_text = f"{job.get('title', '')} {job.get('description', '')}"
        job_skills = set(extract_skills(jd_text))
        matched = sorted(resume_skills & job_skills)
        missing = sorted(job_skills - resume_skills)

        tfidf_val = float(tfidf_sims[idx])
        sem_val = float(semantic_sims[idx])
        skill_val = (len(matched) / len(job_skills)) if job_skills else tfidf_val

        # Weighted hybrid blend: lexical (40%) + semantic (25%) + skill coverage (35%)
        hybrid = (0.40 * tfidf_val + 0.25 * sem_val + 0.35 * skill_val) * 100.0
        final_score = round(min(100.0, max(0.0, hybrid)), 1)

        results.append({
            "job_id": job.get("id"),
            "score": final_score,
            "tfidf_score": round(tfidf_val * 100.0, 1),
            "semantic_score": round(sem_val * 100.0, 1),
            "skill_score": round(skill_val * 100.0, 1),
            "matched_skills": matched,
            "missing_skills": missing,
            "recommendation": _build_recommendation(final_score, missing),
        })

    results.sort(key=lambda item: item["score"], reverse=True)
    return tuple(results)


def score_batch(resume_text: str, jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Score a resume against a batch of jobs with transparent caching and timing."""
    start = time.perf_counter()
    normalized_jobs = [
        {
            "id": job.get("id"),
            "title": str(job.get("title", "")),
            "description": str(job.get("description", "")),
        }
        for job in jobs
    ]
    jobs_json = json.dumps(normalized_jobs, sort_keys=True)
    cache_key = hashlib.sha256(f"{resume_text.strip()}||{jobs_json}".encode("utf-8")).hexdigest()

    hits_before = _score_batch_cached.cache_info().hits
    scored = list(_score_batch_cached(cache_key, resume_text, jobs_json))
    cached = _score_batch_cached.cache_info().hits > hits_before

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return {
        "results": scored,
        "inference_ms": elapsed_ms,
        "cached": cached,
        "model_version": MODEL_VERSION,
    }


def score_match(resume_text: str, job_description: str, job_title: str = "") -> dict[str, Any]:
    """Convenience wrapper for scoring a single resume against one job description."""
    batch = score_batch(
        resume_text,
        [{"id": None, "title": job_title, "description": job_description}],
    )
    result = dict(batch["results"][0])
    result["inference_ms"] = batch["inference_ms"]
    return result
