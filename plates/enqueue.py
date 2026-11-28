from __future__ import annotations

from jobs.models import Job
from jobs.queue import enqueue
from library.models import VideoSet
from plates.pipeline import ANALYSIS_VERSION


def enqueue_plate_scan(video_set: VideoSet, *, priority: int = 100):
    """Queue plate recognition for one video set (deduplicated)."""
    job, created = enqueue(
        Job.Type.PLATE_SCAN,
        f"plates:{video_set.pk}:v{ANALYSIS_VERSION}",
        video_set=video_set,
        priority=priority,
    )
    if created:
        VideoSet.objects.filter(pk=video_set.pk).update(
            plate_scan_state=VideoSet.PlateScanState.QUEUED
        )
    return job, created
