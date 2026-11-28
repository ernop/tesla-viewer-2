from __future__ import annotations

from django.db import IntegrityError, transaction

from jobs.models import Job


def enqueue(
    job_type: str,
    dedup_key: str,
    *,
    source=None,
    video_set=None,
    priority: int = 100,
) -> tuple[Job, bool]:
    """Queue a job unless an identical one is already queued or running.

    Returns (job, created).
    """
    existing = Job.objects.filter(
        type=job_type, dedup_key=dedup_key, state__in=Job.ACTIVE_STATES
    ).first()
    if existing is not None:
        return existing, False
    try:
        with transaction.atomic():
            job = Job.objects.create(
                type=job_type,
                dedup_key=dedup_key,
                source=source,
                video_set=video_set,
                priority=priority,
            )
    except IntegrityError:
        # Lost a race with another enqueuer; the active job exists now.
        job = Job.objects.get(
            type=job_type, dedup_key=dedup_key, state__in=Job.ACTIVE_STATES
        )
        return job, False
    return job, True
