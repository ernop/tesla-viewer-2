"""Source scanning: walk a media source, group clips into persistent
VideoSets, probe durations incrementally, and extract locations."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from django.db import transaction

from library import teslacam
from library.location import first_sei_gps, probe_mp4_place, read_event_sidecar
from library.media import MediaError, probe_duration
from library.models import MediaSource, VideoFile, VideoSet

LOGGER = logging.getLogger("tv2.scanner")

PROBE_THREADS = 8


def run_scan_job(job) -> None:
    source: MediaSource = job.source
    if source is None:
        raise RuntimeError("Scan job has no source.")
    root = Path(source.path)
    if not root.is_dir():
        source.available = False
        source.save(update_fields=["available"])
        raise RuntimeError(f"Source folder is not attached: {source.path}")
    source.available = True
    source.save(update_fields=["available"])

    job.report_progress(0, 0, "Walking folder…", force=True)
    clips, skipped = teslacam.collect_clips(root)
    LOGGER.info(
        "Source %s: %d Tesla clips found (%d non-Tesla mp4 skipped).",
        source, len(clips), skipped,
    )

    groups = _group_clips(root, clips)
    total_groups = len(groups)
    changed_files: list[VideoFile] = []
    seen_paths: set[str] = set()
    for index, (kind, key, group) in enumerate(groups):
        video_set = _upsert_set(source, root, kind, key, group)
        changed_files.extend(_upsert_files(video_set, group, seen_paths))
        job.report_progress(index + 1, total_groups, f"Indexed {index + 1}/{total_groups} video sets")

    _mark_missing(source, seen_paths)
    _probe_durations(job, changed_files)

    sets = VideoSet.objects.filter(source=source)
    for video_set in sets:
        _recompute_span(video_set)
    _enrich_locations(job, sets)

    source.last_scan_at = datetime.now()
    source.save(update_fields=["last_scan_at"])
    job.report_progress(
        total_groups,
        total_groups,
        f"Scan complete: {len(clips)} clips in {total_groups} video sets.",
        force=True,
    )


def _group_clips(
    root: Path, clips: list[teslacam.ParsedClip]
) -> list[tuple[str, str, list[teslacam.ParsedClip]]]:
    by_event: dict[tuple[str, str], list[teslacam.ParsedClip]] = {}
    loose: dict[str, list[teslacam.ParsedClip]] = {}
    for clip in clips:
        if clip.event_dir:
            by_event.setdefault((clip.kind, clip.event_dir), []).append(clip)
        else:
            loose.setdefault(clip.kind, []).append(clip)
    groups: list[tuple[str, str, list[teslacam.ParsedClip]]] = []
    for (kind, event_dir), group in by_event.items():
        groups.append((kind, event_dir, group))
    for kind, group in loose.items():
        for cluster in teslacam.cluster_adjacent(group):
            start = min(item.stamp for item in cluster)
            key = f"{kind}:{start:%Y-%m-%d_%H-%M-%S}"
            groups.append((kind, key, cluster))
    groups.sort(key=lambda item: min(clip.stamp for clip in item[2]))
    return groups


def _upsert_set(
    source: MediaSource,
    root: Path,
    kind: str,
    key: str,
    group: list[teslacam.ParsedClip],
) -> VideoSet:
    start = min(item.stamp for item in group)
    video_set = VideoSet.objects.filter(source=source, kind=kind, key=key).first()
    if video_set is None and kind == "recent":
        # A rescan can shift a Recent cluster's start (new adjacent files),
        # changing its key. Reuse the set that already owns these files.
        video_set = _existing_recent_set(source, group)
        if video_set is not None:
            video_set.key = key
    if video_set is None:
        video_set = VideoSet(source=source, kind=kind, key=key)
    video_set.start = start
    if video_set.pk is None or not video_set.city:
        _apply_sidecar(video_set, root, group)
    video_set.save()
    return video_set


def _existing_recent_set(
    source: MediaSource, group: list[teslacam.ParsedClip]
) -> VideoSet | None:
    paths = [str(item.path) for item in group]
    owners = (
        VideoFile.objects.filter(path__in=paths, video_set__source=source,
                                 video_set__kind="recent")
        .values_list("video_set_id", flat=True)
    )
    counts: dict[int, int] = {}
    for set_id in owners:
        counts[set_id] = counts.get(set_id, 0) + 1
    if not counts:
        return None
    best_id = max(counts, key=counts.get)
    return VideoSet.objects.filter(pk=best_id).first()


def _apply_sidecar(
    video_set: VideoSet, root: Path, group: list[teslacam.ParsedClip]
) -> None:
    if not group[0].event_dir:
        return
    folder = root / group[0].event_dir
    if not folder.is_dir():
        folder = group[0].path.parent
    meta = read_event_sidecar(folder)
    if meta.city:
        video_set.city = meta.city
    if meta.street:
        video_set.street = meta.street
    if meta.reason:
        video_set.reason = meta.reason
    if meta.latitude is not None:
        video_set.latitude = meta.latitude
    if meta.longitude is not None:
        video_set.longitude = meta.longitude
    if meta.source:
        video_set.location_source = meta.source


def _upsert_files(
    video_set: VideoSet,
    group: list[teslacam.ParsedClip],
    seen_paths: set[str],
) -> list[VideoFile]:
    """Create or update VideoFile rows; return files needing a duration probe."""
    changed: list[VideoFile] = []
    existing = {
        item.path: item
        for item in VideoFile.objects.filter(path__in=[str(c.path) for c in group])
    }
    for clip in group:
        path_str = str(clip.path)
        seen_paths.add(path_str)
        row = existing.get(path_str)
        if row is None:
            row = VideoFile(
                video_set=video_set,
                path=path_str,
                camera=clip.camera,
                stamp=clip.stamp,
                size_bytes=clip.size_bytes,
                mtime_ns=clip.mtime_ns,
            )
            row.save()
            changed.append(row)
            continue
        updates: list[str] = []
        if row.video_set_id != video_set.pk:
            row.video_set = video_set
            updates.append("video_set")
        if row.missing:
            row.missing = False
            updates.append("missing")
        if row.mtime_ns != clip.mtime_ns or row.size_bytes != clip.size_bytes:
            row.mtime_ns = clip.mtime_ns
            row.size_bytes = clip.size_bytes
            row.duration_source = "tesla-minute-default"
            updates += ["mtime_ns", "size_bytes", "duration_source"]
        if updates:
            row.save(update_fields=updates)
        if row.duration_source == "tesla-minute-default":
            changed.append(row)
    return changed


def _mark_missing(source: MediaSource, seen_paths: set[str]) -> None:
    stale = VideoFile.objects.filter(video_set__source=source, missing=False).exclude(
        path__in=seen_paths
    )
    count = stale.update(missing=True)
    if count:
        LOGGER.info("Source %s: marked %d files missing.", source, count)


def _probe_durations(job, files: list[VideoFile]) -> None:
    if not files:
        return
    total = len(files)
    done = 0

    def probe(video_file: VideoFile) -> tuple[VideoFile, float | None, str]:
        try:
            return video_file, probe_duration(Path(video_file.path)), ""
        except MediaError as exc:
            return video_file, None, str(exc)

    with ThreadPoolExecutor(max_workers=PROBE_THREADS) as pool:
        futures = [pool.submit(probe, item) for item in files]
        for future in as_completed(futures):
            video_file, duration, error = future.result()
            done += 1
            if duration is not None:
                video_file.duration_sec = duration
                video_file.duration_source = "ffprobe"
                video_file.damaged = False
            else:
                video_file.damaged = True
                LOGGER.warning("Probe failed: %s", error)
            video_file.save(update_fields=["duration_sec", "duration_source", "damaged"])
            job.report_progress(done, total, f"Probed {done}/{total} clip durations")


def _recompute_span(video_set: VideoSet) -> None:
    files = list(video_set.files.filter(missing=False))
    if not files:
        return
    start = min(item.stamp for item in files)
    last_stamp = max(item.stamp for item in files)
    last_durations = [
        item.duration_sec for item in files if item.stamp == last_stamp
    ]
    duration = (last_stamp - start).total_seconds() + max(last_durations)
    with transaction.atomic():
        video_set.start = start
        video_set.duration_sec = duration
        video_set.end = video_set.computed_end
        video_set.save(update_fields=["start", "duration_sec", "end"])


def _enrich_locations(job, sets) -> None:
    """Fill city/street from MP4 tags and lat/lon from GPS SEI when absent."""
    pending = [
        item
        for item in sets
        if not item.city or item.latitude is None or item.longitude is None
    ]
    total = len(pending)
    for index, video_set in enumerate(pending):
        first = (
            video_set.files.filter(missing=False)
            .order_by("stamp")
            .filter(camera="front")
            .first()
        ) or video_set.files.filter(missing=False).order_by("stamp").first()
        if first is None:
            continue
        path = Path(first.path)
        updates: list[str] = []
        if not video_set.city or not video_set.street:
            city, street = probe_mp4_place(path)
            if city and not video_set.city:
                video_set.city = city
                updates.append("city")
            if street and not video_set.street:
                video_set.street = street
                updates.append("street")
            if updates and not video_set.location_source:
                video_set.location_source = "mp4"
                updates.append("location_source")
        if video_set.latitude is None or video_set.longitude is None:
            latitude, longitude = first_sei_gps(path)
            if latitude is not None and longitude is not None:
                video_set.latitude = latitude
                video_set.longitude = longitude
                video_set.location_source = "sei"
                updates += ["latitude", "longitude", "location_source"]
        if updates:
            video_set.save(update_fields=list(dict.fromkeys(updates)))
        job.report_progress(index + 1, total, f"Locations {index + 1}/{total}")
