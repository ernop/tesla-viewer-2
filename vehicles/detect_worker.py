"""Subprocess Stage-1 worker: YOLO26m ONNX detection + ByteTrack tracking + crop export.

Runs in its own Python process so ONNX Runtime frees 100% of its CUDA context
VRAM upon exit before Stage 2 loads Ollama.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from library.media import probe_video_size
from vehicles import gpu
from vehicles.detector import DETECTOR_GPU_GB, Yolo26Detector
from vehicles.extract import iter_video_set_frames
from vehicles.tracker import VehicleTracker


def run_stage1(spec: dict) -> dict:
    clips = spec["clips"]
    if not clips:
        return {"provider": "", "frames_processed": 0, "tracks": []}

    models_dir = Path(spec["models_dir"])
    crops_dir = Path(spec["crops_dir"])
    if crops_dir.exists():
        shutil.rmtree(crops_dir)
    media_root = Path(spec["media_root"])
    fps = float(spec.get("fps", 4.0))
    lane = spec.get("lane", "backfill")
    who = spec.get("who", "Tesla Viewer 2: vehicle detector")

    first_w = clips[0].get("width")
    first_h = clips[0].get("height")
    if not first_w or not first_h:
        first_w, first_h = probe_video_size(Path(clips[0]["path"]))
        clips[0]["width"], clips[0]["height"] = first_w, first_h

    for clip in clips:
        if not clip.get("width") or not clip.get("height"):
            w, h = probe_video_size(Path(clip["path"]))
            clip["width"], clip["height"] = w, h

    gpu.configure(who, lane, minutes=10, wait=gpu.QUEUE_WAIT_SECONDS)
    frames_processed = 0
    with gpu.held("YOLO26m vehicle detector", DETECTOR_GPU_GB):
        detector = Yolo26Detector(models_dir)
        tracker = VehicleTracker(first_w, first_h, save_crops=True)
        for sample in iter_video_set_frames(clips, fps=fps):
            boxes = detector.detect(sample.image)
            tracker.update(
                boxes,
                elapsed_ms=sample.elapsed_ms,
                local_ms=sample.local_ms,
                video_file_id=sample.video_file_id,
                frame_bgr=sample.image,
            )
            frames_processed += 1
        finalized = tracker.finalize(crops_dir=crops_dir)
        peak_gb = gpu._using(os.getpid())

    serialized = []
    for trk in finalized:
        crop_rel = (
            str(trk.crop_path.relative_to(media_root))
            if trk.crop_path is not None
            else ""
        )
        sec_rel = (
            str(trk.secondary_crop_path.relative_to(media_root))
            if trk.secondary_crop_path is not None
            else ""
        )
        serialized.append(
            {
                "track_number": trk.track_number,
                "detector_label": trk.detector_label,
                "first_elapsed_ms": trk.first_elapsed_ms,
                "last_elapsed_ms": trk.last_elapsed_ms,
                "best_elapsed_ms": trk.best_elapsed_ms,
                "frame_count": trk.frame_count,
                "best_bbox": list(trk.best_bbox),
                "best_detect_confidence": trk.best_detect_confidence,
                "best_sharpness": trk.best_sharpness,
                "crop_image": crop_rel,
                "secondary_crop_image": sec_rel,
                "observations": [
                    {
                        "elapsed_ms": o.elapsed_ms,
                        "bbox": list(o.bbox),
                    }
                    for o in trk.observations
                ],
            }
        )

    return {
        "provider": detector.active_provider,
        "peak_gpu_gb": round(peak_gb, 3),
        "frames_processed": frames_processed,
        "tracks": serialized,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 vehicle detection + tracking worker.")
    parser.add_argument("--spec", required=True, help="Input JSON specification path.")
    parser.add_argument("--out", required=True, help="Output JSON tracks manifest path.")
    args = parser.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    result = run_stage1(spec)
    Path(args.out).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
