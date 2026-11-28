from datetime import datetime

from django.contrib import admin, messages
from django.utils.html import format_html

from jobs.models import Job
from server.adminutils import admin_link

STATE_COLORS = {
    "queued": "#8a6d00",
    "running": "#0a58ca",
    "complete": "#1a7f37",
    "failed": "#b02a37",
    "cancelled": "#6c757d",
}


@admin.register(Job)
class JobAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "type",
        "state_badge",
        "target",
        "progress_bar",
        "message",
        "rate",
        "created_at",
        "elapsed",
    )
    list_filter = ("type", "state")
    search_fields = ("dedup_key", "message", "error")
    readonly_fields = [field.name for field in Job._meta.fields]
    actions = ("retry_jobs", "cancel_jobs")
    change_list_template = "admin/jobs/job/change_list.html"
    list_per_page = 50

    def has_add_permission(self, request):
        return False

    @admin.display(description="State", ordering="state")
    def state_badge(self, obj: Job):
        color = STATE_COLORS.get(obj.state, "#333")
        return format_html(
            '<b style="color:{}">{}</b>', color, obj.get_state_display()
        )

    @admin.display(description="Target")
    def target(self, obj: Job):
        return admin_link(obj.video_set or obj.source)

    @admin.display(description="Progress")
    def progress_bar(self, obj: Job):
        if not obj.progress_total:
            return "—"
        percent = min(100, round(100 * obj.progress_done / obj.progress_total))
        return format_html(
            '<div style="width:120px;background:#ddd;border-radius:3px">'
            '<div style="width:{}%;background:#0a58ca;color:#fff;font-size:11px;'
            'text-align:center;border-radius:3px">{}%</div></div>'
            "<small>{}/{}</small>",
            percent, percent, obj.progress_done, obj.progress_total,
        )

    @admin.display(description="Elapsed")
    def elapsed(self, obj: Job):
        if obj.started_at is None:
            return "—"
        end = obj.finished_at or datetime.now()
        return f"{(end - obj.started_at).total_seconds():.0f}s"

    @admin.action(description="Retry selected failed/cancelled jobs")
    def retry_jobs(self, request, queryset):
        count = queryset.filter(
            state__in=(Job.State.FAILED, Job.State.CANCELLED)
        ).update(state=Job.State.QUEUED, error="", message="Re-queued manually.")
        self.message_user(request, f"Re-queued {count} job(s).", messages.SUCCESS)

    @admin.action(description="Cancel selected queued jobs")
    def cancel_jobs(self, request, queryset):
        count = queryset.filter(state=Job.State.QUEUED).update(
            state=Job.State.CANCELLED, message="Cancelled manually."
        )
        self.message_user(request, f"Cancelled {count} job(s).", messages.SUCCESS)
