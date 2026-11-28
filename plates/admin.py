import json

from django.contrib import admin, messages
from django.utils.html import format_html

from plates.models import AnalysisResult, FrameSample, Plate, PlateDetection, Sighting
from server.adminutils import admin_link, changelist_link, thumbnail

QUALITY_COLORS = {
    "rejected": "#b02a37",
    "low": "#8a6d00",
    "candidate": "#0a58ca",
    "good": "#1a7f37",
    "verified": "#116329",
}

STATUS_COLORS = {
    "accepted": "#1a7f37",
    "needs_review": "#8a6d00",
    "rejected": "#b02a37",
    "retry_queued": "#0a58ca",
}


def quality_badge(level: str):
    return format_html(
        '<b style="color:{}">{}</b>', QUALITY_COLORS.get(level, "#333"), level
    )


class PlateSightingInline(admin.TabularInline):
    model = Sighting
    extra = 0
    can_delete = False
    fields = (
        "video_set_link", "first_wall_time", "hit_count",
        "first_in_set", "best_crop", "best_vehicle",
    )
    readonly_fields = fields
    ordering = ("-first_wall_time",)
    verbose_name_plural = "Sightings (video sets containing this plate)"

    def has_add_permission(self, request, obj=None):
        return False

    @admin.display(description="Video set")
    def video_set_link(self, obj: Sighting):
        return admin_link(obj.video_set)

    @admin.display(description="First seen at")
    def first_in_set(self, obj: Sighting):
        return f"{obj.first_elapsed_ms / 1000:.0f}s into the video"

    @admin.display(description="Plate crop")
    def best_crop(self, obj: Sighting):
        return thumbnail(obj.best_detection.crop_image if obj.best_detection else None)

    @admin.display(description="Vehicle")
    def best_vehicle(self, obj: Sighting):
        return thumbnail(
            obj.best_detection.vehicle_image if obj.best_detection else None, height=60
        )


@admin.register(Plate)
class PlateAdmin(admin.ModelAdmin):
    list_display = (
        "text",
        "crop",
        "vehicle",
        "jurisdiction",
        "review_status",
        "sighting_count",
        "detection_count",
        "first_seen",
        "last_seen",
        "detections_link",
    )
    list_filter = ("review_status", "jurisdiction_code", "series_kind")
    search_fields = ("text",)
    date_hierarchy = "last_seen"
    inlines = (PlateSightingInline,)
    actions = ("mark_verified", "mark_needs_review", "mark_rejected", "merge_plates")
    readonly_fields = (
        "text", "big_crop", "big_vehicle", "jurisdiction_code", "jurisdiction_name",
        "series_id", "series_label", "series_kind", "jurisdiction_confidence",
        "alternatives_pretty", "first_seen", "last_seen", "detection_count",
        "sighting_count", "best_detection", "merged_into", "created_at", "updated_at",
    )
    fields = (
        "text", "big_crop", "big_vehicle", "review_status", "notes",
        "jurisdiction_code", "jurisdiction_name", "series_label", "series_kind",
        "jurisdiction_confidence", "alternatives_pretty",
        "first_seen", "last_seen", "detection_count", "sighting_count",
        "merged_into",
    )

    def has_add_permission(self, request):
        return False

    @admin.display(description="Crop")
    def crop(self, obj: Plate):
        return thumbnail(obj.best_detection.crop_image if obj.best_detection else None)

    @admin.display(description="Vehicle")
    def vehicle(self, obj: Plate):
        return thumbnail(
            obj.best_detection.vehicle_image if obj.best_detection else None, height=54
        )

    @admin.display(description="Best plate crop")
    def big_crop(self, obj: Plate):
        return thumbnail(
            obj.best_detection.crop_image if obj.best_detection else None, height=90
        )

    @admin.display(description="Best vehicle view")
    def big_vehicle(self, obj: Plate):
        return thumbnail(
            obj.best_detection.vehicle_image if obj.best_detection else None, height=220
        )

    @admin.display(description="Jurisdiction", ordering="jurisdiction_code")
    def jurisdiction(self, obj: Plate):
        if not obj.jurisdiction_code:
            return "Unclassified"
        return format_html(
            "<b>{}</b> {}<br><small>{}</small>",
            obj.jurisdiction_code,
            f"{obj.jurisdiction_confidence:.0%}",
            obj.series_label,
        )

    @admin.display(description="Alternatives")
    def alternatives_pretty(self, obj: Plate):
        if not obj.jurisdiction_alternatives:
            return "—"
        return format_html(
            "<pre style='margin:0'>{}</pre>",
            json.dumps(obj.jurisdiction_alternatives, indent=2),
        )

    @admin.display(description="Detections")
    def detections_link(self, obj: Plate):
        return changelist_link(
            PlateDetection, f"{obj.detection_count} detections", plate__id__exact=obj.pk
        )

    @admin.action(description="Mark verified")
    def mark_verified(self, request, queryset):
        count = queryset.update(review_status=Plate.ReviewStatus.VERIFIED)
        self.message_user(request, f"Marked {count} plate(s) verified.", messages.SUCCESS)

    @admin.action(description="Mark needs review")
    def mark_needs_review(self, request, queryset):
        count = queryset.update(review_status=Plate.ReviewStatus.NEEDS_REVIEW)
        self.message_user(request, f"Marked {count} plate(s) for review.", messages.SUCCESS)

    @admin.action(description="Mark rejected")
    def mark_rejected(self, request, queryset):
        count = queryset.update(review_status=Plate.ReviewStatus.REJECTED)
        self.message_user(request, f"Rejected {count} plate(s).", messages.SUCCESS)

    @admin.action(description="Merge selected plates into the most-seen one")
    def merge_plates(self, request, queryset):
        from plates.pipeline import _upsert_sighting, update_plate_rollups

        plates = list(queryset)
        if len(plates) < 2:
            self.message_user(request, "Select at least two plates.", messages.WARNING)
            return
        target = max(plates, key=lambda item: (item.sighting_count, item.detection_count))
        merged = [item for item in plates if item.pk != target.pk]
        affected_sets = set()
        for plate in merged:
            affected_sets.update(
                plate.sightings.values_list("video_set_id", flat=True)
            )
            # Evidence-preserving: detections move; original text stays on the
            # detection rows (raw_text/norm_text) so the merge is auditable.
            plate.detections.update(plate=target)
            plate.sightings.all().delete()
            plate.review_status = Plate.ReviewStatus.MERGED
            plate.merged_into = target
            plate.save(update_fields=["review_status", "merged_into"])
            update_plate_rollups(plate)
        for video_set_id in affected_sets:
            from library.models import VideoSet

            _upsert_sighting(target, VideoSet.objects.get(pk=video_set_id))
        update_plate_rollups(target)
        self.message_user(
            request,
            f"Merged {len(merged)} plate(s) into {target.text}.",
            messages.SUCCESS,
        )


@admin.register(PlateDetection)
class PlateDetectionAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "crop",
        "norm_text",
        "plate_link",
        "quality",
        "status_badge",
        "ocr_confidence",
        "jurisdiction_code",
        "when",
        "video_set_link",
    )
    list_filter = ("quality_level", "status", "jurisdiction_code", "analysis_version")
    search_fields = ("norm_text", "raw_text")
    actions = ("accept_detections", "send_to_review", "reject_detections")
    list_select_related = ("frame", "frame__video_set", "plate")
    readonly_fields = (
        "big_crop", "big_vehicle", "big_frame", "frame", "plate", "raw_text",
        "norm_text", "ocr_confidence", "detect_confidence", "ocr_alternatives",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "quality_level", "quality_score",
        "factors_pretty", "jurisdiction_code", "series_label",
        "jurisdiction_confidence", "alternatives_pretty", "analysis_version",
        "created_at", "crop_image", "vehicle_image",
    )
    fields = (
        "big_crop", "big_vehicle", "big_frame", "norm_text", "raw_text", "plate",
        "frame", "status", "rejection_reason", "quality_level", "quality_score",
        "factors_pretty", "ocr_confidence", "detect_confidence",
        "jurisdiction_code", "series_label", "jurisdiction_confidence",
        "alternatives_pretty", "analysis_version",
    )

    def has_add_permission(self, request):
        return False

    @admin.display(description="Crop")
    def crop(self, obj: PlateDetection):
        return thumbnail(obj.crop_image)

    @admin.display(description="Plate")
    def plate_link(self, obj: PlateDetection):
        return admin_link(obj.plate) if obj.plate_id else "—"

    @admin.display(description="Quality", ordering="quality_score")
    def quality(self, obj: PlateDetection):
        return format_html(
            "{}<br><small>{}</small>",
            quality_badge(obj.quality_level),
            f"{obj.quality_score:.2f}",
        )

    @admin.display(description="Status", ordering="status")
    def status_badge(self, obj: PlateDetection):
        badge = format_html(
            '<b style="color:{}">{}</b>',
            STATUS_COLORS.get(obj.status, "#333"),
            obj.get_status_display(),
        )
        if obj.rejection_reason:
            return format_html("{}<br><small>{}</small>", badge, obj.rejection_reason)
        return badge

    @admin.display(description="When", ordering="frame__elapsed_ms")
    def when(self, obj: PlateDetection):
        return f"{obj.frame.wall_time:%Y-%m-%d %H:%M:%S} (+{obj.frame.elapsed_ms / 1000:.0f}s)"

    @admin.display(description="Video set")
    def video_set_link(self, obj: PlateDetection):
        return admin_link(obj.frame.video_set)

    @admin.display(description="Plate crop")
    def big_crop(self, obj: PlateDetection):
        return thumbnail(obj.crop_image, height=90)

    @admin.display(description="Vehicle context")
    def big_vehicle(self, obj: PlateDetection):
        return thumbnail(obj.vehicle_image, height=220)

    @admin.display(description="Full frame")
    def big_frame(self, obj: PlateDetection):
        return thumbnail(obj.frame.image, height=220)

    @admin.display(description="Quality factors")
    def factors_pretty(self, obj: PlateDetection):
        return format_html(
            "<pre style='margin:0'>{}</pre>", json.dumps(obj.quality_factors, indent=2)
        )

    @admin.display(description="Jurisdiction alternatives")
    def alternatives_pretty(self, obj: PlateDetection):
        if not obj.jurisdiction_alternatives:
            return "—"
        return format_html(
            "<pre style='margin:0'>{}</pre>",
            json.dumps(obj.jurisdiction_alternatives, indent=2),
        )

    @admin.action(description="Accept (link to plate identity)")
    def accept_detections(self, request, queryset):
        from plates.pipeline import _upsert_sighting, update_plate_rollups

        count = 0
        touched: set[tuple[int, int]] = set()
        for detection in queryset.select_related("frame__video_set"):
            plate, _ = Plate.objects.get_or_create(text=detection.norm_text)
            detection.status = PlateDetection.Status.ACCEPTED
            detection.rejection_reason = ""
            detection.plate = plate
            detection.save(update_fields=["status", "rejection_reason", "plate"])
            touched.add((plate.pk, detection.frame.video_set_id))
            count += 1
        from library.models import VideoSet

        for plate_pk, set_pk in touched:
            _upsert_sighting(Plate.objects.get(pk=plate_pk), VideoSet.objects.get(pk=set_pk))
            update_plate_rollups(Plate.objects.get(pk=plate_pk))
        self.message_user(request, f"Accepted {count} detection(s).", messages.SUCCESS)

    @admin.action(description="Send to needs-review")
    def send_to_review(self, request, queryset):
        count = queryset.update(status=PlateDetection.Status.NEEDS_REVIEW)
        self.message_user(request, f"Sent {count} detection(s) to review.", messages.SUCCESS)

    @admin.action(description="Reject (manual decision)")
    def reject_detections(self, request, queryset):
        from plates.pipeline import update_plate_rollups

        plates = set(
            queryset.exclude(plate=None).values_list("plate_id", flat=True)
        )
        count = queryset.update(
            status=PlateDetection.Status.REJECTED,
            rejection_reason="Rejected manually in review.",
        )
        for plate in Plate.objects.filter(pk__in=plates):
            update_plate_rollups(plate)
        self.message_user(request, f"Rejected {count} detection(s).", messages.SUCCESS)


@admin.register(FrameSample)
class FrameSampleAdmin(admin.ModelAdmin):
    list_display = (
        "id", "video_set_link", "camera", "elapsed", "wall_time",
        "detection_count", "preview",
    )
    list_filter = ("camera", "analysis_version")
    list_select_related = ("video_set",)
    readonly_fields = [field.name for field in FrameSample._meta.fields] + ["preview_big"]

    def has_add_permission(self, request):
        return False

    def get_queryset(self, request):
        return super().get_queryset(request)

    @admin.display(description="Video set")
    def video_set_link(self, obj: FrameSample):
        return admin_link(obj.video_set)

    @admin.display(description="Elapsed", ordering="elapsed_ms")
    def elapsed(self, obj: FrameSample):
        return f"{obj.elapsed_ms / 1000:.0f}s"

    @admin.display(description="Frame")
    def preview(self, obj: FrameSample):
        return thumbnail(obj.image)

    @admin.display(description="Frame image")
    def preview_big(self, obj: FrameSample):
        return thumbnail(obj.image, height=300)


@admin.register(Sighting)
class SightingAdmin(admin.ModelAdmin):
    list_display = (
        "id", "plate_link", "crop", "video_set_link", "first_wall_time",
        "hit_count",
    )
    list_filter = ("video_set__kind",)
    search_fields = ("plate__text",)
    date_hierarchy = "first_wall_time"
    list_select_related = ("plate", "video_set", "best_detection")
    readonly_fields = [field.name for field in Sighting._meta.fields]

    def has_add_permission(self, request):
        return False

    @admin.display(description="Plate")
    def plate_link(self, obj: Sighting):
        return admin_link(obj.plate)

    @admin.display(description="Best crop")
    def crop(self, obj: Sighting):
        return thumbnail(obj.best_detection.crop_image if obj.best_detection else None)

    @admin.display(description="Video set")
    def video_set_link(self, obj: Sighting):
        return admin_link(obj.video_set)


@admin.register(AnalysisResult)
class AnalysisResultAdmin(admin.ModelAdmin):
    list_display = ("id", "kind", "version", "subject", "confidence", "created_at")
    list_filter = ("kind", "version")
    readonly_fields = [field.name for field in AnalysisResult._meta.fields] + ["result_pretty"]

    def has_add_permission(self, request):
        return False

    @admin.display(description="Subject")
    def subject(self, obj: AnalysisResult):
        return admin_link(obj.plate or obj.detection)

    @admin.display(description="Result")
    def result_pretty(self, obj: AnalysisResult):
        return format_html(
            "<pre style='margin:0'>{}</pre>", json.dumps(obj.result, indent=2)
        )
