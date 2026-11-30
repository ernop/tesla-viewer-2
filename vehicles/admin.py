import json

from django.contrib import admin
from django.utils.html import format_html

from server.adminutils import admin_link, thumbnail
from vehicles.models import VehicleTrack


@admin.register(VehicleTrack)
class VehicleTrackAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "crop",
        "make",
        "model",
        "years",
        "color",
        "body_type",
        "confidence",
        "identifiable",
        "plate_link",
        "when",
        "video_set_link",
    )
    list_filter = (
        "identifiable",
        "make",
        "body_type",
        "color",
        "detector_label",
        "classifier_model",
    )
    search_fields = ("make", "model", "generation", "trim", "visual_cues", "plate__text")
    list_select_related = ("video_set", "plate")
    date_hierarchy = "first_wall_time"
    readonly_fields = (
        "big_crop",
        "big_secondary_crop",
        "video_set",
        "plate",
        "camera",
        "track_number",
        "detector_label",
        "first_elapsed_ms",
        "last_elapsed_ms",
        "best_elapsed_ms",
        "first_wall_time",
        "last_wall_time",
        "frame_count",
        "best_bbox_x1",
        "best_bbox_y1",
        "best_bbox_x2",
        "best_bbox_y2",
        "best_detect_confidence",
        "best_sharpness",
        "classifier_model",
        "identifiable",
        "make",
        "model",
        "generation",
        "year_min",
        "year_max",
        "trim",
        "body_type",
        "color",
        "view_angle",
        "confidence",
        "visual_cues",
        "error",
        "raw_pretty",
        "analysis_version",
        "created_at",
    )
    fields = (
        "big_crop",
        "big_secondary_crop",
        "video_set",
        "plate",
        "camera",
        "track_number",
        "detector_label",
        "identifiable",
        "make",
        "model",
        "generation",
        "year_min",
        "year_max",
        "trim",
        "body_type",
        "color",
        "view_angle",
        "confidence",
        "visual_cues",
        "classifier_model",
        "first_wall_time",
        "last_wall_time",
        "first_elapsed_ms",
        "last_elapsed_ms",
        "best_elapsed_ms",
        "frame_count",
        "best_detect_confidence",
        "best_sharpness",
        "error",
        "raw_pretty",
        "analysis_version",
    )

    def has_add_permission(self, request):
        return False

    @admin.display(description="Crop")
    def crop(self, obj: VehicleTrack):
        return thumbnail(obj.crop_image, height=46)

    @admin.display(description="Primary crop")
    def big_crop(self, obj: VehicleTrack):
        return thumbnail(obj.crop_image, height=220)

    @admin.display(description="Secondary crop")
    def big_secondary_crop(self, obj: VehicleTrack):
        return thumbnail(obj.secondary_crop_image, height=220)

    @admin.display(description="Years", ordering="year_min")
    def years(self, obj: VehicleTrack):
        return obj.year_range_label or "—"

    @admin.display(description="Plate")
    def plate_link(self, obj: VehicleTrack):
        return admin_link(obj.plate) if obj.plate_id else "—"

    @admin.display(description="When", ordering="first_elapsed_ms")
    def when(self, obj: VehicleTrack):
        return f"{obj.first_wall_time:%Y-%m-%d %H:%M:%S} (+{obj.first_elapsed_ms / 1000:.0f}s)"

    @admin.display(description="Video set")
    def video_set_link(self, obj: VehicleTrack):
        return admin_link(obj.video_set)

    @admin.display(description="Raw classifier JSON")
    def raw_pretty(self, obj: VehicleTrack):
        if not obj.raw_response:
            return "—"
        return format_html(
            "<pre style='margin:0'>{}</pre>",
            json.dumps(obj.raw_response, indent=2),
        )
