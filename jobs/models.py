from __future__ import annotations

import time
from datetime import datetime

from django.db import models
from django.db.models import Q


class Job(models.Model):
    """A durable background job. The row is the source of truth: queue
    position, progress, and outcome all live here and survive restarts."""

    class Type(models.TextChoices):
        SCAN_SOURCE = "scan_source", "Scan source"
        PLATE_SCAN = "plate_scan", "Plate scan"
        VEHICLE_SCAN = "vehicle_scan", "Vehicle scan"

    class State(models.TextChoices):
        QUEUED = "queued", "Queued"
        RUNNING = "running", "Running"
        COMPLETE = "complete", "Complete"
        FAILED = "failed", "Failed"
        CANCELLED = "cancelled", "Cancelled"

    ACTIVE_STATES = (State.QUEUED, State.RUNNING)

    type = models.CharField(max_length=32, choices=Type.choices)
    state = models.CharField(
        max_length=16, choices=State.choices, default=State.QUEUED, db_index=True
    )
    # Deduplication key for the work unit, e.g. "scan:3" or "plates:41:v1".
    dedup_key = models.CharField(max_length=200)
    priority = models.IntegerField(default=100, help_text="Lower runs first.")

    source = models.ForeignKey(
        "library.MediaSource", null=True, blank=True,
        on_delete=models.CASCADE, related_name="jobs",
    )
    video_set = models.ForeignKey(
        "library.VideoSet", null=True, blank=True,
        on_delete=models.CASCADE, related_name="jobs",
    )

    progress_done = models.IntegerField(default=0)
    progress_total = models.IntegerField(default=0)
    message = models.CharField(max_length=300, blank=True, default="")
    rate = models.FloatField(default=0.0, help_text="Items per second.")
    error = models.TextField(blank=True, default="")
    attempts = models.IntegerField(default=0)

    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["type", "dedup_key"],
                condition=Q(state__in=("queued", "running")),
                name="job_unique_active_dedup",
            )
        ]

    def __str__(self) -> str:
        return f"{self.get_type_display()} [{self.state}] {self.dedup_key}"

    # -- progress reporting (called from workers) ---------------------------

    _last_progress_write = 0.0

    def report_progress(
        self,
        done: int,
        total: int,
        message: str = "",
        *,
        min_interval: float = 0.5,
        force: bool = False,
    ) -> None:
        """Throttled progress write so tight loops do not hammer SQLite."""
        now = time.monotonic()
        if not force and now - self._last_progress_write < min_interval:
            return
        self._last_progress_write = now
        self.progress_done = done
        self.progress_total = total
        if message:
            self.message = message[:300]
        if self.started_at is not None and done:
            elapsed = (datetime.now() - self.started_at).total_seconds()
            if elapsed > 0:
                self.rate = round(done / elapsed, 2)
        Job.objects.filter(pk=self.pk).update(
            progress_done=self.progress_done,
            progress_total=self.progress_total,
            message=self.message,
            rate=self.rate,
        )
