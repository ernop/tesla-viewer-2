from __future__ import annotations

from django.db import models


class VehicleTrack(models.Model):
    """One tracked vehicle in a video set, with best crops and make/model/year attributes."""

    video_set = models.ForeignKey(
        "library.VideoSet", on_delete=models.CASCADE, related_name="vehicle_tracks"
    )
    plate = models.ForeignKey(
        "plates.Plate",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="vehicle_tracks",
    )

    camera = models.CharField(max_length=32, default="front")
    track_number = models.IntegerField()
    detector_label = models.CharField(max_length=32, default="car")

    first_elapsed_ms = models.IntegerField()
    last_elapsed_ms = models.IntegerField()
    best_elapsed_ms = models.IntegerField()
    first_wall_time = models.DateTimeField(db_index=True)
    last_wall_time = models.DateTimeField(db_index=True)
    frame_count = models.IntegerField(default=0)

    best_bbox_x1 = models.IntegerField(default=0)
    best_bbox_y1 = models.IntegerField(default=0)
    best_bbox_x2 = models.IntegerField(default=0)
    best_bbox_y2 = models.IntegerField(default=0)
    best_detect_confidence = models.FloatField(default=0.0)
    best_sharpness = models.FloatField(default=0.0)

    crop_image = models.FileField(upload_to="vehicle_tracks/", blank=True, default="")
    secondary_crop_image = models.FileField(
        upload_to="vehicle_tracks/", blank=True, default=""
    )

    classifier_model = models.CharField(max_length=100, blank=True, default="")
    identifiable = models.BooleanField(default=False, db_index=True)
    make = models.CharField(max_length=80, blank=True, default="", db_index=True)
    model = models.CharField(max_length=120, blank=True, default="", db_index=True)
    generation = models.CharField(max_length=120, blank=True, default="")
    year_min = models.IntegerField(null=True, blank=True)
    year_max = models.IntegerField(null=True, blank=True)
    trim = models.CharField(max_length=80, blank=True, default="")
    body_type = models.CharField(max_length=32, blank=True, default="", db_index=True)
    color = models.CharField(max_length=40, blank=True, default="", db_index=True)
    view_angle = models.CharField(max_length=32, blank=True, default="")
    confidence = models.FloatField(default=0.0)
    visual_cues = models.TextField(blank=True, default="")
    error = models.TextField(blank=True, default="")
    raw_response = models.JSONField(default=dict, blank=True)

    analysis_version = models.IntegerField(default=1)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["video_set", "first_elapsed_ms", "track_number"]
        constraints = [
            models.UniqueConstraint(
                fields=["video_set", "camera", "track_number", "analysis_version"],
                name="vehicletrack_unique_track",
            )
        ]
        indexes = [
            models.Index(fields=["video_set", "make", "model"]),
            models.Index(fields=["make", "model"]),
        ]

    @property
    def year_range_label(self) -> str:
        if self.year_min and self.year_max:
            if self.year_min == self.year_max:
                return str(self.year_min)
            return f"{self.year_min}-{self.year_max}"
        if self.year_min:
            return str(self.year_min)
        if self.year_max:
            return str(self.year_max)
        return ""

    def __str__(self) -> str:
        label = " ".join(
            part for part in (self.year_range_label, self.make, self.model) if part
        )
        return f"#{self.track_number} {label or self.detector_label}"
