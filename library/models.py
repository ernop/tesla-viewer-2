from __future__ import annotations

from datetime import timedelta

from django.db import models

CAMERA_LABELS = {
    "front": "Front",
    "back": "Rear",
    "left_repeater": "Left repeater",
    "right_repeater": "Right repeater",
    "left_pillar": "Left pillar",
    "right_pillar": "Right pillar",
}

CAMERA_ORDER = [
    "front",
    "back",
    "left_repeater",
    "right_repeater",
    "left_pillar",
    "right_pillar",
]


def camera_label(camera: str) -> str:
    return CAMERA_LABELS.get(camera, camera.replace("_", " "))


class MediaSource(models.Model):
    """A configured local video folder (USB drive, copied archive, ...)."""

    path = models.CharField(max_length=500, unique=True)
    label = models.CharField(max_length=200, blank=True, default="")
    available = models.BooleanField(
        default=True, help_text="Whether the folder was attached at the last scan."
    )
    created_at = models.DateTimeField(auto_now_add=True)
    last_scan_at = models.DateTimeField(null=True, blank=True)
    notes = models.TextField(blank=True, default="")

    class Meta:
        ordering = ["label", "path"]

    def __str__(self) -> str:
        return self.label or self.path


class VideoSet(models.Model):
    """One coherent recording event: several synchronized cameras, each
    backed by many one-minute files, presented as a single video."""

    class Kind(models.TextChoices):
        SAVED = "saved", "Saved"
        SENTRY = "sentry", "Sentry"
        RECENT = "recent", "Recent"
        OTHER = "other", "Other"

    class PlateScanState(models.TextChoices):
        NONE = "none", "Not scanned"
        QUEUED = "queued", "Queued"
        RUNNING = "running", "Running"
        COMPLETE = "complete", "Complete"
        FAILED = "failed", "Failed"

    source = models.ForeignKey(
        MediaSource, on_delete=models.CASCADE, related_name="video_sets"
    )
    kind = models.CharField(max_length=16, choices=Kind.choices)
    # Natural key inside the source: SavedClips/Sentry event folder path, or
    # a "<kind>:<start>" cluster key for Recent footage.
    key = models.CharField(max_length=300)
    start = models.DateTimeField(db_index=True)
    end = models.DateTimeField(null=True, blank=True)
    duration_sec = models.FloatField(default=0.0)

    event_label = models.CharField(max_length=200, blank=True, default="")
    reason = models.CharField(max_length=200, blank=True, default="")
    city = models.CharField(max_length=200, blank=True, default="")
    street = models.CharField(max_length=200, blank=True, default="")
    latitude = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)
    location_source = models.CharField(max_length=32, blank=True, default="")

    plate_scan_state = models.CharField(
        max_length=16,
        choices=PlateScanState.choices,
        default=PlateScanState.NONE,
        db_index=True,
    )
    plate_scan_version = models.IntegerField(default=0)
    vehicle_scan_state = models.CharField(
        max_length=16,
        choices=PlateScanState.choices,
        default=PlateScanState.NONE,
        db_index=True,
    )
    vehicle_scan_version = models.IntegerField(default=0)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-start"]
        constraints = [
            models.UniqueConstraint(
                fields=["source", "kind", "key"], name="videoset_natural_key"
            )
        ]

    def __str__(self) -> str:
        return f"{self.get_kind_display()} {self.start:%Y-%m-%d %H:%M:%S}"

    @property
    def computed_end(self):
        return self.start + timedelta(seconds=self.duration_sec)

    def cameras(self) -> list[str]:
        names = set(self.files.values_list("camera", flat=True))
        ordered = [name for name in CAMERA_ORDER if name in names]
        return ordered + sorted(names - set(CAMERA_ORDER))

    def place(self) -> str:
        return ", ".join(part for part in (self.city, self.street) if part)

    def segment_for(self, camera: str, elapsed_sec: float):
        """Resolve an event-relative time to (VideoFile, local_sec)."""
        files = list(
            self.files.filter(camera=camera).order_by("stamp", "path")
        )
        if not files or elapsed_sec < 0:
            return None
        for index, item in enumerate(files):
            start = (item.stamp - self.start).total_seconds()
            local = elapsed_sec - start
            if local < -1e-3:
                continue
            nxt = files[index + 1] if index + 1 < len(files) else None
            if nxt is not None:
                next_start = (nxt.stamp - self.start).total_seconds()
                if elapsed_sec >= next_start:
                    continue
            if local < item.duration_sec:
                return item, max(0.0, local)
        last = files[-1]
        local = elapsed_sec - (last.stamp - self.start).total_seconds()
        if 0 <= local <= last.duration_sec + 0.5:
            return last, min(max(local, 0.0), max(last.duration_sec - 0.001, 0.0))
        return None


class VideoFile(models.Model):
    """One physical clip file belonging to a video set."""

    video_set = models.ForeignKey(
        VideoSet, on_delete=models.CASCADE, related_name="files"
    )
    path = models.CharField(max_length=500, unique=True)
    camera = models.CharField(max_length=32, db_index=True)
    stamp = models.DateTimeField(help_text="Clip start (from the filename).")
    duration_sec = models.FloatField(default=60.0)
    duration_source = models.CharField(max_length=32, default="tesla-minute-default")
    size_bytes = models.BigIntegerField(default=0)
    mtime_ns = models.BigIntegerField(default=0)
    missing = models.BooleanField(default=False)
    damaged = models.BooleanField(default=False)

    class Meta:
        ordering = ["stamp", "camera"]

    def __str__(self) -> str:
        return f"{self.camera} {self.stamp:%Y-%m-%d %H:%M:%S}"

    @property
    def camera_display(self) -> str:
        return camera_label(self.camera)
