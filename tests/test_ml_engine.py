"""Unit tests for the hybrid NLP & skill-gap scoring engine."""
from ml_service.engine import extract_skills, score_batch, score_match


def test_extract_skills_aliases_and_boundaries():
    text = "Built RESTful APIs with DRF, Flask, sklearn, and Postgres. Styled pages in HTML5 & CSS3."
    skills = extract_skills(text)
    assert "django rest framework" in skills
    assert "rest api" in skills
    assert "flask" in skills
    assert "scikit-learn" in skills
    assert "postgresql" in skills
    assert "html" in skills
    assert "css" in skills
    # Ensure 'ml' does NOT falsely trigger on 'html'
    assert "machine learning" not in skills


def test_score_batch_ranks_best_role_first():
    resume = (
        "Python developer experienced in Django, Flask, REST APIs, scikit-learn, pandas, "
        "numpy, HTML, CSS, Git, and debugging backend services."
    )
    jobs = [
        {"id": 1, "title": "Frontend Intern", "description": "React TypeScript CSS HTML UI design"},
        {
            "id": 2,
            "title": "Python & ML Intern",
            "description": "Python Django Flask REST APIs machine learning scikit-learn HTML CSS debugging",
        },
        {"id": 3, "title": "DevOps Intern", "description": "Kubernetes AWS Terraform Linux CI/CD"},
    ]
    out = score_batch(resume, jobs)
    assert len(out["results"]) == 3
    assert out["results"][0]["job_id"] == 2
    assert out["results"][0]["score"] > out["results"][1]["score"]
    assert "django" in out["results"][0]["matched_skills"]
    assert "machine learning" in out["results"][0]["missing_skills"]


def test_score_batch_uses_lru_cache_on_repeat():
    resume = "Python Flask Django SQL REST APIs Docker"
    jobs = [{"id": 10, "title": "Backend", "description": "Python Flask SQL Docker"}]
    first = score_batch(resume, jobs)
    second = score_batch(resume, jobs)
    assert second["cached"] is True
    assert first["results"] == second["results"]


def test_score_match_empty_resume():
    res = score_match("", "Python Django PostgreSQL")
    assert res["score"] == 0.0
    assert res["matched_skills"] == []
    assert "python" in res["missing_skills"]
