from django.contrib import admin, messages
from django.utils.html import format_html

from jobs.models import Job
from jobs.queue import enqueue
from library.models import MediaSource, VideoFile, VideoSet
from plates.models import Sighting
from server.adminutils import admin_link, changelist_link, duration_label, thumbnail
from vehicles.models import VehicleTrack


class VideoFileInline(admin.TabularInline):
    model = VideoFile
    extra = 0
    can_delete = False
    fields = ("camera", "stamp", "duration_sec", "path", "missing", "damaged")
    readonly_fields = fields
    ordering = ("stamp", "camera")

    def has_add_permission(self, request, obj=None):
        return False


class SightingInline(admin.TabularInline):
    model = Sighting
    extra = 0
    can_delete = False
    fields = ("plate_link", "hit_count", "first_wall_time", "last_wall_time", "best_crop")
    readonly_fields = fields
    verbose_name = "Plate sighting"
    verbose_name_plural = "Plate sightings"

    def has_add_permission(self, request, obj=None):
        return False

    @admin.display(description="Plate")
    def plate_link(self, obj):
        return admin_link(obj.plate)

    @admin.display(description="Best crop")
    def best_crop(self, obj):
        return thumbnail(obj.best_detection.crop_image if obj.best_detection else None)


@admin.register(MediaSource)
class MediaSourceAdmin(admin.ModelAdmin):
    list_display = (
        "label",
        "path",
        "available",
        "video_sets_link",
        "file_count",
        "last_scan_at",
    )
    actions = ("queue_rescan",)

    @admin.display(description="Video sets")
    def video_sets_link(self, obj: MediaSource):
        return changelist_link(
            VideoSet, f"{obj.video_sets.count()} sets", source__id__exact=obj.pk
        )

    @admin.display(description="Files")
    def file_count(self, obj: MediaSource):
        return VideoFile.objects.filter(video_set__source=obj).count()

    @admin.action(description="Queue rescan of selected sources")
    def queue_rescan(self, request, queryset):
        queued = 0
        for source in queryset:
            _, created = enqueue(
                Job.Type.SCAN_SOURCE, f"scan:{source.pk}", source=source, priority=50
            )
            queued += int(created)
        self.message_user(request, f"Queued {queued} scan(s).", messages.SUCCESS)


@admin.register(VideoSet)
class VideoSetAdmin(admin.ModelAdmin):
    list_display = (
        "__str__",
        "kind",
        "duration",
        "camera_list",
        "place_label",
        "source_link",
        "plate_scan_state",
        "plates_link",
        "vehicle_scan_state",
        "vehicles_link",
        "reason",
    )
    list_filter = ("kind", "plate_scan_state", "vehicle_scan_state", "source")
    date_hierarchy = "start"
    search_fields = ("city", "street", "key", "reason")
    readonly_fields = (
        "source", "kind", "key", "start", "end", "duration_sec", "created_at",
        "updated_at", "plate_scan_state", "plate_scan_version",
        "vehicle_scan_state", "vehicle_scan_version", "location_source",
    )
    inlines = (SightingInline, VideoFileInline)
    actions = (
        "queue_plate_scan",
        "queue_plate_rescan",
        "queue_vehicle_scan",
        "queue_vehicle_rescan",
    )

    @admin.display(description="Duration", ordering="duration_sec")
    def duration(self, obj: VideoSet):
        return duration_label(obj.duration_sec)

    @admin.display(description="Cameras")
    def camera_list(self, obj: VideoSet):
        return ", ".join(obj.cameras()) or "—"

    @admin.display(description="Place")
    def place_label(self, obj: VideoSet):
        place = obj.place()
        if obj.latitude is not None and obj.longitude is not None:
            url = (
                f"https://www.openstreetmap.org/?mlat={obj.latitude}&mlon={obj.longitude}"
                f"#map=17/{obj.latitude}/{obj.longitude}"
            )
            return format_html('<a href="{}" target="_blank">{}</a>', url, place or "map")
        return place or "—"

    @admin.display(description="Source")
    def source_link(self, obj: VideoSet):
        return admin_link(obj.source)

    @admin.display(description="Plates")
    def plates_link(self, obj: VideoSet):
        count = obj.sightings.count()
        if not count:
            return "0"
        return changelist_link(Sighting, str(count), video_set__id__exact=obj.pk)

    @admin.display(description="Vehicles")
    def vehicles_link(self, obj: VideoSet):
        count = obj.vehicle_tracks.count()
        if not count:
            return "0"
        return changelist_link(VehicleTrack, str(count), video_set__id__exact=obj.pk)

    def _queue(self, request, queryset, force: bool):
        from plates.enqueue import enqueue_plate_scan

        queued = 0
        for video_set in queryset:
            if not force and video_set.plate_scan_state == VideoSet.PlateScanState.COMPLETE:
                continue
            _, created = enqueue_plate_scan(video_set, priority=10)
            queued += int(created)
        self.message_user(request, f"Queued {queued} plate scan(s).", messages.SUCCESS)

    def _queue_vehicles(self, request, queryset, force: bool):
        from vehicles.enqueue import enqueue_vehicle_scan

        queued = 0
        for video_set in queryset:
            if not force and video_set.vehicle_scan_state == VideoSet.PlateScanState.COMPLETE:
                continue
            _, created = enqueue_vehicle_scan(video_set, priority=10)
            queued += int(created)
        self.message_user(request, f"Queued {queued} vehicle scan(s).", messages.SUCCESS)

    @admin.action(description="Queue plate scan (unprocessed only)")
    def queue_plate_scan(self, request, queryset):
        self._queue(request, queryset, force=False)

    @admin.action(description="Queue plate re-scan (force)")
    def queue_plate_rescan(self, request, queryset):
        self._queue(request, queryset, force=True)

    @admin.action(description="Queue vehicle scan (unprocessed only)")
    def queue_vehicle_scan(self, request, queryset):
        self._queue_vehicles(request, queryset, force=False)

    @admin.action(description="Queue vehicle re-scan (force)")
    def queue_vehicle_rescan(self, request, queryset):
        self._queue_vehicles(request, queryset, force=True)


@admin.register(VideoFile)
class VideoFileAdmin(admin.ModelAdmin):
    list_display = (
        "stamp",
        "camera",
        "duration_sec",
        "video_set_link",
        "size_mb",
        "missing",
        "damaged",
    )
    list_filter = ("camera", "missing", "damaged", "video_set__kind")
    date_hierarchy = "stamp"
    search_fields = ("path",)
    readonly_fields = [field.name for field in VideoFile._meta.fields]

    def has_add_permission(self, request):
        return False

    @admin.display(description="Video set")
    def video_set_link(self, obj: VideoFile):
        return admin_link(obj.video_set)

    @admin.display(description="Size")
    def size_mb(self, obj: VideoFile):
        return f"{obj.size_bytes / 1_000_000:.1f} MB"
