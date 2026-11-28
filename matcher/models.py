from django.db import models


class Job(models.Model):
    title = models.CharField(max_length=160)
    company = models.CharField(max_length=160)
    description = models.TextField()
    location = models.CharField(max_length=160, blank=True, default='Remote')
    job_type = models.CharField(max_length=60, blank=True, default='Internship')
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['title']

    def __str__(self):
        return f'{self.title} at {self.company}'


class MatchHistory(models.Model):
    resume_text = models.TextField()
    resume_filename = models.CharField(max_length=255, blank=True, default='')
    job = models.ForeignKey(Job, on_delete=models.CASCADE, null=True, blank=True)
    custom_job_title = models.CharField(max_length=160, blank=True, default='')
    score = models.FloatField()
    tfidf_score = models.FloatField(default=0.0)
    semantic_score = models.FloatField(default=0.0)
    skill_score = models.FloatField(default=0.0)
    matched_skills = models.JSONField(default=list)
    missing_skills = models.JSONField(default=list)
    recommendation = models.CharField(max_length=300, blank=True, default='')
    engine_source = models.CharField(max_length=40, default='flask_microservice')
    inference_ms = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        target = self.job.title if self.job else (self.custom_job_title or 'Custom JD')
        return f'{target} ({self.score}%)'
