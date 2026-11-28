"""Django REST API tests including Flask microservice orchestration & fallback."""
import os
from unittest.mock import patch

import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "matcher.settings")
django.setup()

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from rest_framework.test import APIClient

from matcher.models import Job, MatchHistory


class JobMatchDjangoAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.job = Job.objects.create(
            title="Python & ML Intern",
            company="Diffzene",
            description="Python Django Flask REST APIs machine learning HTML CSS",
            location="Remote",
        )

    def test_jobs_list_and_create(self):
        res = self.client.get("/api/jobs/")
        assert res.status_code == 200
        assert len(res.json()) == 1

        create_res = self.client.post(
            "/api/jobs/",
            {
                "title": "Backend Intern",
                "company": "Acme",
                "description": "Python FastAPI PostgreSQL Docker",
                "location": "Remote",
            },
            format="json",
        )
        assert create_res.status_code == 201
        assert Job.objects.count() == 2

    def test_match_fallback_when_flask_unreachable(self):
        with patch("matcher.ml_client.requests.post", side_effect=OSError("Connection refused")):
            res = self.client.post(
                "/api/match/",
                {"resume_text": "Python Django Flask REST APIs HTML CSS scikit-learn"},
                format="json",
            )
        assert res.status_code == 200
        data = res.json()
        assert data["engine_source"] == "local_fallback"
        assert len(data["results"]) == 1
        assert MatchHistory.objects.count() == 1

    def test_match_with_txt_file_upload_and_custom_jd(self):
        resume_file = SimpleUploadedFile(
            "resume.txt",
            b"Python Django Flask REST APIs PostgreSQL Docker Git machine learning",
            content_type="text/plain",
        )
        with patch("matcher.ml_client.requests.post", side_effect=OSError("offline")):
            res = self.client.post(
                "/api/match/",
                {
                    "resume_file": resume_file,
                    "custom_title": "Diffzene Python Intern",
                    "custom_jd": "Looking for Python, Django, Flask, REST API, and machine learning skills.",
                },
                format="multipart",
            )
        assert res.status_code == 200
        data = res.json()
        assert data["resume_filename"] == "resume.txt"
        assert data["results"][0]["job"]["title"] == "Diffzene Python Intern"
        assert "django" in data["results"][0]["matched_skills"]
