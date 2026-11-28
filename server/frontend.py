"""Serves the built SPA (frontend/dist) through Django so one process runs
the whole app. During frontend development, use `npm run dev` in frontend/
which proxies /api and /media to this server."""

from __future__ import annotations

from pathlib import Path

from django.http import HttpResponse

DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

MISSING = """<!doctype html>
<title>Tesla Viewer 2</title>
<body style="font-family:system-ui;background:#111;color:#ddd;padding:3rem">
<h1>Frontend not built</h1>
<p>Run <code>npm install && npm run build</code> in <code>frontend/</code>,
or use the <a href="/admin/" style="color:#7ab7ff">admin</a>.</p>
</body>"""


def frontend_view(request, path: str = ""):
    index = DIST / "index.html"
    if not index.is_file():
        return HttpResponse(MISSING, status=503)
    return HttpResponse(index.read_bytes())
