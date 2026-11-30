from __future__ import annotations

from jobs.models import Job
from jobs.queue import enqueue
from library.models import VideoSet

ANALYSIS_VERSION = 1


def enqueue_vehicle_scan(video_set: VideoSet, *, priority: int = 100):
    """Queue vehicle detection + make/model/year classification for one video set."""
    job, created = enqueue(
        Job.Type.VEHICLE_SCAN,
        f"vehicles:{video_set.pk}:v{ANALYSIS_VERSION}",
        video_set=video_set,
        priority=priority,
    )
    if created:
        VideoSet.objects.filter(pk=video_set.pk).update(
            vehicle_scan_state=VideoSet.PlateScanState.QUEUED
        )
    return job, created
