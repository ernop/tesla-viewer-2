"""TeslaCam folder conventions: filename parsing and event classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

CLIP_NAME = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{2}-\d{2}-\d{2})-(?P<camera>.+)\.mp4$",
    re.IGNORECASE,
)

# Tesla writes one-minute files. A gap larger than this starts a new event.
ADJACENT_GAP = timedelta(seconds=90)
DEFAULT_SEGMENT_SEC = 60.0

CAMERA_ALIASES = {"rear": "back"}

KNOWN_SKIP_NAMES = {"event.mp4"}

# Protected footage is out of scope: never index or attempt to decode it.
SKIP_DIR_NAMES = {"encryptedclips"}


@dataclass
class ParsedClip:
    path: Path
    stamp: datetime
    camera: str
    kind: str
    event_dir: str | None
    size_bytes: int
    mtime_ns: int


def normalize_camera(raw: str) -> str:
    name = raw.strip().lower()
    return CAMERA_ALIASES.get(name, name)


def parse_clip_name(name: str) -> tuple[datetime, str] | None:
    match = CLIP_NAME.match(name)
    if match is None:
        return None
    stamp_text = f"{match.group('date')} {match.group('time').replace('-', ':')}"
    try:
        stamp = datetime.strptime(stamp_text, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    camera = normalize_camera(match.group("camera"))
    if not camera:
        return None
    return stamp, camera


def classify_path(path: Path, root: Path) -> tuple[str, str | None]:
    """Return (kind, event_dir) for a clip inside a TeslaCam tree."""
    try:
        relative = path.relative_to(root)
    except ValueError:
        relative = Path(path.name)
    parts = [part.lower() for part in relative.parts]
    event_dir: str | None = None
    kind = "other"
    if "savedclips" in parts:
        kind = "saved"
        event_dir = _event_dir_of(relative, "savedclips")
    elif "sentryclips" in parts:
        kind = "sentry"
        event_dir = _event_dir_of(relative, "sentryclips")
    elif "recentclips" in parts:
        kind = "recent"
    return kind, event_dir


def _event_dir_of(relative: Path, folder_name: str) -> str | None:
    parts = relative.parts
    lowered = [part.lower() for part in parts]
    try:
        index = lowered.index(folder_name)
    except ValueError:
        return None
    if index + 1 >= len(parts) - 1:
        return None
    return str(Path(*parts[: index + 2]))


def collect_clips(root: Path) -> tuple[list[ParsedClip], int]:
    """Walk a source folder and parse every Tesla-named clip.

    Returns (clips, skipped_mp4_count)."""
    clips: list[ParsedClip] = []
    skipped = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative_parts = path.relative_to(root).parts
        except ValueError:
            relative_parts = path.parts
        if any(part.lower() in SKIP_DIR_NAMES for part in relative_parts[:-1]):
            continue
        parsed = parse_clip_name(path.name)
        if parsed is None:
            if path.suffix.lower() == ".mp4" and path.name.lower() not in KNOWN_SKIP_NAMES:
                skipped += 1
            continue
        stamp, camera = parsed
        kind, event_dir = classify_path(path, root)
        try:
            stat = path.stat()
        except OSError:
            continue
        clips.append(
            ParsedClip(
                path=path.resolve(),
                stamp=stamp,
                camera=camera,
                kind=kind,
                event_dir=event_dir,
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
        )
    return clips, skipped


def cluster_adjacent(clips: list[ParsedClip]) -> list[list[ParsedClip]]:
    """Group loose clips (RecentClips) into continuous recording intervals."""
    if not clips:
        return []
    ordered = sorted(clips, key=lambda item: item.stamp)
    groups: list[list[ParsedClip]] = []
    current = [ordered[0]]
    last_stamp = ordered[0].stamp
    for clip in ordered[1:]:
        if clip.stamp - last_stamp <= ADJACENT_GAP:
            current.append(clip)
            if clip.stamp > last_stamp:
                last_stamp = clip.stamp
            continue
        groups.append(current)
        current = [clip]
        last_stamp = clip.stamp
    groups.append(current)
    return groups
