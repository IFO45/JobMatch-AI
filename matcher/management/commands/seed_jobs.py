from django.core.management.base import BaseCommand
from matcher.models import Job

SAMPLE_JOBS = [
    (
        'Python & ML Development Intern',
        'Diffzene',
        'Design and implement web application features using Python, Django, Flask, HTML, and CSS. '
        'Build and maintain RESTful APIs connecting microservices, integrate machine learning models '
        '(scikit-learn, pandas, numpy) into production backends, and assist with debugging and troubleshooting.',
        'Remote',
        'Internship',
    ),
    (
        'Junior Backend Engineer (Python)',
        'TechNova Systems',
        'Develop scalable backend services using Python, Flask, FastAPI, and Django REST Framework. '
        'Design PostgreSQL schemas, optimize SQL queries, containerize services with Docker, and write '
        'automated pytest unit tests on Linux.',
        'Remote',
        'Full-Time',
    ),
    (
        'Machine Learning Intern',
        'DataNest Analytics',
        'Build end-to-end machine learning pipelines using Python, scikit-learn, XGBoost, pandas, and numpy. '
        'Perform feature engineering, NLP text classification, model evaluation, and expose inference endpoints via REST APIs.',
        'Hybrid',
        'Internship',
    ),
    (
        'Applied AI / GenAI Engineer Intern',
        'SynthFlow AI',
        'Develop LLM and RAG workflows using Python, FastAPI, vector search, NLP, and REST APIs. '
        'Evaluate retrieval accuracy, optimize latency, and deploy containerized AI services with Docker and Git.',
        'Remote',
        'Internship',
    ),
    (
        'Full Stack Developer Intern',
        'BrightLabs',
        'Collaborate with engineers to build responsive web apps with HTML, CSS, JavaScript, React, '
        'Python, Django, REST APIs, and SQL databases. Use Git and CI/CD workflows for clean deployments.',
        'Hybrid',
        'Internship',
    ),
    (
        'Data Analyst Intern',
        'MetricPulse',
        'Analyze product and business datasets using SQL, Python, pandas, numpy, and data visualization tools '
        '(Matplotlib, Seaborn, Power BI). Communicate actionable findings to product teams.',
        'Remote',
        'Internship',
    ),
    (
        'DevOps & Cloud Intern',
        'CloudBridge',
        'Maintain CI/CD pipelines with GitHub Actions, Docker, Kubernetes, Linux shell scripting, and AWS cloud infrastructure. '
        'Monitor microservice health, logs, and API reliability.',
        'Hybrid',
        'Internship',
    ),
    (
        'Frontend Developer Intern',
        'PixelWorks Studio',
        'Build clean, accessible user interfaces with HTML, CSS, JavaScript, TypeScript, and React. '
        'Integrate backend REST APIs, debug browser layout issues, and collaborate closely using Git.',
        'Remote',
        'Internship',
    ),
]


class Command(BaseCommand):
    help = 'Seed realistic sample job listings for testing and demos.'

    def handle(self, *args, **kwargs):
        created_count = 0
        for title, company, description, location, job_type in SAMPLE_JOBS:
            _, created = Job.objects.update_or_create(
                title=title,
                company=company,
                defaults={
                    'description': description,
                    'location': location,
                    'job_type': job_type,
                },
            )
            if created:
                created_count += 1
        self.stdout.write(
            self.style.SUCCESS(
                f'Seeded {len(SAMPLE_JOBS)} jobs ({created_count} newly created, existing updated).'
            )
        )
