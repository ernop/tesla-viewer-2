from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import path
from django.views.static import serve

from api.api import api
from server.frontend import DIST, frontend_view

admin.site.site_header = "Tesla Viewer 2"
admin.site.site_title = "Tesla Viewer 2"
admin.site.index_title = "Evidence library"

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", api.urls),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

# SPA catch-all: everything else renders the built frontend (client routing).
urlpatterns += [
    path("assets/<path:path>", serve, {"document_root": DIST / "assets"}),
    path("", frontend_view),
    path("<path:path>", frontend_view),
]
