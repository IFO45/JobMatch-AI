from rest_framework import serializers
from .models import Job, MatchHistory


class JobSerializer(serializers.ModelSerializer):
    class Meta:
        model = Job
        fields = ['id', 'title', 'company', 'description', 'location', 'job_type', 'created_at']


class MatchRequestSerializer(serializers.Serializer):
    resume_text = serializers.CharField(required=False, allow_blank=True, trim_whitespace=True)
    custom_jd = serializers.CharField(required=False, allow_blank=True, trim_whitespace=True)
    custom_title = serializers.CharField(required=False, allow_blank=True, max_length=160, default='Custom Target Role')


class MatchHistorySerializer(serializers.ModelSerializer):
    job = JobSerializer(read_only=True)

    class Meta:
        model = MatchHistory
        fields = [
            'id', 'job', 'custom_job_title', 'resume_filename',
            'score', 'tfidf_score', 'semantic_score', 'skill_score',
            'matched_skills', 'missing_skills', 'recommendation',
            'engine_source', 'inference_ms', 'created_at',
        ]
