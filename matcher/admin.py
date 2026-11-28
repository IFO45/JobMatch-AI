from django.contrib import admin
from .models import Job, MatchHistory


@admin.register(Job)
class JobAdmin(admin.ModelAdmin):
    list_display = ('title', 'company', 'location', 'job_type', 'created_at')
    search_fields = ('title', 'company', 'description')


@admin.register(MatchHistory)
class MatchHistoryAdmin(admin.ModelAdmin):
    list_display = ('id', 'job', 'custom_job_title', 'score', 'engine_source', 'inference_ms', 'created_at')
    list_filter = ('engine_source',)
