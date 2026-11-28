"""Small helpers shared by the admin classes of all apps."""

from __future__ import annotations

from django.urls import reverse
from django.utils.html import format_html


def admin_change_url(obj) -> str:
    return reverse(
        f"admin:{obj._meta.app_label}_{obj._meta.model_name}_change", args=[obj.pk]
    )


def admin_link(obj, label: str | None = None):
    if obj is None or obj.pk is None:
        return "—"
    return format_html('<a href="{}">{}</a>', admin_change_url(obj), label or str(obj))


def changelist_link(model, label: str, **filters):
    url = reverse(f"admin:{model._meta.app_label}_{model._meta.model_name}_changelist")
    if filters:
        query = "&".join(f"{key}={value}" for key, value in filters.items())
        url = f"{url}?{query}"
    return format_html('<a href="{}">{}</a>', url, label)


def thumbnail(file_field, height: int = 40):
    if not file_field:
        return "—"
    return format_html(
        '<a href="{0}" target="_blank">'
        '<img src="{0}" style="height:{1}px;border-radius:3px" loading="lazy"></a>',
        file_field.url,
        height,
    )


def duration_label(seconds: float) -> str:
    total = int(round(seconds or 0))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
