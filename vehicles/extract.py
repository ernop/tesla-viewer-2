"""VFR-safe streaming frame extraction from Tesla MP4 clips via ffmpeg."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from library.media import MediaError, probe_video_size, require_tool


@dataclass
class SampledFrame:
    video_file_id: int
    elapsed_ms: int
    local_ms: int
    image: np.ndarray


def stream_clip_frames(
    source: Path,
    *,
    fps: float = 4.0,
    width: int | None = None,
    height: int | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Stream BGR frames from a video clip at a constant target fps."""
    if fps <= 0:
        raise MediaError("Frame sample rate must be positive.")
    if width is None or height is None:
        width, height = probe_video_size(source)
    ffmpeg = require_tool("ffmpeg")
    frame_bytes = width * height * 3
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vf",
        f"fps={fps}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=frame_bytes * 2,
    )
    frame_index = 0
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf:
                break
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))
            yield frame_index, frame
            frame_index += 1
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=30)
        if rc != 0 and frame_index == 0:
            err = stderr_bytes.decode("utf-8", "replace").strip() or f"exit {rc}"
            raise MediaError(f"ffmpeg failed streaming {source.name}: {err}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()


def iter_video_set_frames(
    clips: list[dict],
    *,
    fps: float = 4.0,
) -> Iterator[SampledFrame]:
    """Stream frames across ordered clips, skipping overlapping clip timestamps."""
    last_elapsed_ms = -1
    for clip in clips:
        clip_path = Path(clip["path"])
        offset_ms = int(round(float(clip["offset_sec"]) * 1000))
        width = clip.get("width")
        height = clip.get("height")
        for idx, image in stream_clip_frames(
            clip_path,
            fps=fps,
            width=width,
            height=height,
        ):
            local_ms = int(round((idx / fps) * 1000))
            elapsed_ms = offset_ms + local_ms
            if elapsed_ms <= last_elapsed_ms:
                continue
            last_elapsed_ms = elapsed_ms
            yield SampledFrame(
                video_file_id=int(clip["video_file_id"]),
                elapsed_ms=elapsed_ms,
                local_ms=local_ms,
                image=image,
            )
