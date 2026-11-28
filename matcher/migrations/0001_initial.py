import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name='Job',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('title', models.CharField(max_length=160)),
                ('company', models.CharField(max_length=160)),
                ('description', models.TextField()),
                ('location', models.CharField(blank=True, default='Remote', max_length=160)),
                ('job_type', models.CharField(blank=True, default='Internship', max_length=60)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
            ],
            options={
                'ordering': ['title'],
            },
        ),
        migrations.CreateModel(
            name='MatchHistory',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('resume_text', models.TextField()),
                ('resume_filename', models.CharField(blank=True, default='', max_length=255)),
                ('custom_job_title', models.CharField(blank=True, default='', max_length=160)),
                ('score', models.FloatField()),
                ('tfidf_score', models.FloatField(default=0.0)),
                ('semantic_score', models.FloatField(default=0.0)),
                ('skill_score', models.FloatField(default=0.0)),
                ('matched_skills', models.JSONField(default=list)),
                ('missing_skills', models.JSONField(default=list)),
                ('recommendation', models.CharField(blank=True, default='', max_length=300)),
                ('engine_source', models.CharField(default='flask_microservice', max_length=40)),
                ('inference_ms', models.FloatField(default=0.0)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('job', models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.CASCADE, to='matcher.job')),
            ],
            options={
                'ordering': ['-created_at'],
            },
        ),
    ]
