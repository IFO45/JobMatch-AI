from django.shortcuts import render
from rest_framework import status
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.response import Response

from .ml_client import check_ml_service_health, score_resume_against_jobs
from .models import Job, MatchHistory
from .resume_parser import ResumeParseError, extract_text_from_upload
from .serializers import JobSerializer, MatchHistorySerializer, MatchRequestSerializer


def home(request):
    return render(request, 'index.html')


@api_view(['GET'])
def health_check(request):
    ml_status = check_ml_service_health()
    return Response({
        'status': 'ok',
        'django': 'ready',
        'ml_service': ml_status,
    }, status=status.HTTP_200_OK)


@api_view(['GET', 'POST'])
def jobs_list(request):
    if request.method == 'POST':
        serializer = JobSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        job = serializer.save()
        return Response(JobSerializer(job).data, status=status.HTTP_201_CREATED)

    jobs = Job.objects.all().order_by('title')
    return Response(JobSerializer(jobs, many=True).data)


@api_view(['POST'])
@parser_classes([JSONParser, MultiPartParser, FormParser])
def match_jobs(request):
    serializer = MatchRequestSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)

    resume_text = (serializer.validated_data.get('resume_text') or '').strip()
    custom_jd = (serializer.validated_data.get('custom_jd') or '').strip()
    custom_title = (serializer.validated_data.get('custom_title') or 'Custom Target Role').strip()
    resume_filename = ''

    uploaded = request.FILES.get('resume_file')
    if uploaded is not None:
        resume_filename = uploaded.name
        try:
            extracted = extract_text_from_upload(uploaded)
            resume_text = f'{extracted}\n{resume_text}'.strip() if resume_text else extracted
        except ResumeParseError as exc:
            return Response({'detail': str(exc)}, status=status.HTTP_400_BAD_REQUEST)

    if len(resume_text) < 10:
        return Response(
            {'detail': 'Provide at least 10 characters of resume text or upload a PDF/DOCX/TXT resume.'},
            status=status.HTTP_400_BAD_REQUEST,
        )

    # Mode 1: Match against a single custom Job Description
    if custom_jd:
        if len(custom_jd) < 15:
            return Response(
                {'detail': 'Custom job description must be at least 15 characters long.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        job_payload = [{'id': 'custom', 'title': custom_title, 'description': custom_jd}]
        ml_response = score_resume_against_jobs(resume_text, job_payload)
        match = ml_response['results'][0]

        MatchHistory.objects.create(
            resume_text=resume_text,
            resume_filename=resume_filename,
            job=None,
            custom_job_title=custom_title,
            score=match['score'],
            tfidf_score=match['tfidf_score'],
            semantic_score=match['semantic_score'],
            skill_score=match['skill_score'],
            matched_skills=match['matched_skills'],
            missing_skills=match['missing_skills'],
            recommendation=match['recommendation'],
            engine_source=ml_response['engine_source'],
            inference_ms=ml_response['inference_ms'],
        )
        return Response({
            'results': [{
                'job': {
                    'id': None,
                    'title': custom_title,
                    'company': 'Custom Job Description',
                    'location': 'Target Role',
                    'job_type': 'Custom',
                    'description': custom_jd,
                },
                **match,
            }],
            'engine_source': ml_response['engine_source'],
            'inference_ms': ml_response['inference_ms'],
            'cached': ml_response['cached'],
            'model_version': ml_response['model_version'],
            'resume_filename': resume_filename,
            'extracted_chars': len(resume_text),
        }, status=status.HTTP_200_OK)

    # Mode 2: Match against all jobs stored in Django DB
    all_jobs = list(Job.objects.all())
    if not all_jobs:
        return Response(
            {'detail': 'No jobs available in database. Run `python manage.py seed_jobs` first.'},
            status=status.HTTP_404_NOT_FOUND,
        )

    job_map = {job.id: job for job in all_jobs}
    jobs_payload = [
        {'id': job.id, 'title': job.title, 'description': job.description}
        for job in all_jobs
    ]

    ml_response = score_resume_against_jobs(resume_text, jobs_payload)
    enriched_results = []
    history_records = []

    for item in ml_response['results']:
        job_obj = job_map.get(item['job_id'])
        if job_obj is None:
            continue
        history_records.append(MatchHistory(
            resume_text=resume_text,
            resume_filename=resume_filename,
            job=job_obj,
            score=item['score'],
            tfidf_score=item['tfidf_score'],
            semantic_score=item['semantic_score'],
            skill_score=item['skill_score'],
            matched_skills=item['matched_skills'],
            missing_skills=item['missing_skills'],
            recommendation=item['recommendation'],
            engine_source=ml_response['engine_source'],
            inference_ms=ml_response['inference_ms'],
        ))
        enriched_results.append({
            'job': JobSerializer(job_obj).data,
            **item,
        })

    if history_records:
        MatchHistory.objects.bulk_create(history_records)

    return Response({
        'results': enriched_results,
        'engine_source': ml_response['engine_source'],
        'inference_ms': ml_response['inference_ms'],
        'cached': ml_response['cached'],
        'model_version': ml_response['model_version'],
        'resume_filename': resume_filename,
        'extracted_chars': len(resume_text),
    }, status=status.HTTP_200_OK)


@api_view(['GET'])
def history_list(request):
    history = MatchHistory.objects.select_related('job').order_by('-created_at')[:30]
    return Response(MatchHistorySerializer(history, many=True).data)
