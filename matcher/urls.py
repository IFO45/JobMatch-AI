from django.contrib import admin
from django.urls import path
from . import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.home, name='home'),
    path('api/health/', views.health_check, name='health'),
    path('api/jobs/', views.jobs_list, name='jobs'),
    path('api/match/', views.match_jobs, name='match'),
    path('api/history/', views.history_list, name='history'),
]
