"""ONNX vehicle detector (YOLO26m COCO) for Tesla Viewer 2."""

from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LOGGER = logging.getLogger("tv2.vehicles.detector")

YOLO26M_URL = "https://huggingface.co/onnx-community/yolo26m-ONNX/resolve/main/onnx/model.onnx"
DETECTOR_MODEL_NAME = "yolo26m-coco"
DETECTOR_FILENAME = "yolo26m-coco.onnx"
DETECTOR_INPUT_SIZE = 640

# Measured on RTX 3090 (2026-11-30): 0.525 GB peak during inference; claim 1.5 GB with margin.
DETECTOR_GPU_GB = 1.5

COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

DETECTOR_CONF_THRESH = 0.20
DETECTOR_NMS_IOU = 0.70


@dataclass(frozen=True)
class VehicleBox:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height


def onnx_providers() -> list[str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in available:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def ensure_yolo26m_model(models_dir: Path) -> Path:
    """Return local path to yolo26m-coco.onnx, downloading atomically if missing."""
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / DETECTOR_FILENAME
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return dest

    tmp = dest.with_suffix(".onnx.tmp")
    LOGGER.info("Downloading %s to %s", YOLO26M_URL, dest)
    req = urllib.request.Request(YOLO26M_URL, headers={"User-Agent": "tesla-viewer-2/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Failed downloading {YOLO26M_URL}: HTTP {resp.status}")
            with open(tmp, "wb") as handle:
                while chunk := resp.read(1024 * 1024):
                    handle.write(chunk)
        if tmp.stat().st_size < 1_000_000:
            raise RuntimeError(f"Downloaded {YOLO26M_URL} looks truncated ({tmp.stat().st_size} bytes)")
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def _box_iou_single(box: tuple[int, int, int, int], others: list[tuple[int, int, int, int]]) -> np.ndarray:
    arr = np.asarray(others, dtype=np.float32)
    ix1 = np.maximum(box[0], arr[:, 0])
    iy1 = np.maximum(box[1], arr[:, 1])
    ix2 = np.minimum(box[2], arr[:, 2])
    iy2 = np.minimum(box[3], arr[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = float((box[2] - box[0]) * (box[3] - box[1]))
    area_b = (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])
    union = np.maximum(1e-6, area_a + area_b - inter)
    return inter / union


def nms_vehicle_boxes(boxes: list[VehicleBox], iou_thresh: float = DETECTOR_NMS_IOU) -> list[VehicleBox]:
    """Class-agnostic NMS to collapse duplicate queries across vehicle classes."""
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    kept: list[VehicleBox] = []
    kept_coords: list[tuple[int, int, int, int]] = []
    for box in ordered:
        coords = (box.x1, box.y1, box.x2, box.y2)
        if kept_coords:
            ious = _box_iou_single(coords, kept_coords)
            if float(ious.max()) >= iou_thresh:
                continue
        kept.append(box)
        kept_coords.append(coords)
    return kept


def decode_yolo26_outputs(
    logits: np.ndarray,
    pred_boxes: np.ndarray,
    frame_w: int,
    frame_h: int,
    *,
    conf_thresh: float = DETECTOR_CONF_THRESH,
    nms_iou: float = DETECTOR_NMS_IOU,
) -> list[VehicleBox]:
    """Decode YOLO26 ONNX (logits [1, N, 80], pred_boxes [1, N, 4] norm cxcywh)."""
    raw_logits = np.asarray(logits[0], dtype=np.float32)
    probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -50.0, 50.0)))
    scores = probs.max(axis=-1)
    cls_ids = probs.argmax(axis=-1)
    boxes = np.asarray(pred_boxes[0], dtype=np.float32)

    candidates: list[VehicleBox] = []
    for idx in range(len(scores)):
        cls_id = int(cls_ids[idx])
        label = COCO_VEHICLE_CLASSES.get(cls_id)
        if label is None:
            continue
        score = float(scores[idx])
        if score < conf_thresh:
            continue
        cx, cy, bw, bh = boxes[idx]
        x1 = max(0, min(frame_w - 1, int(round(float(cx - bw / 2.0) * frame_w))))
        y1 = max(0, min(frame_h - 1, int(round(float(cy - bh / 2.0) * frame_h))))
        x2 = max(0, min(frame_w, int(round(float(cx + bw / 2.0) * frame_w))))
        y2 = max(0, min(frame_h, int(round(float(cy + bh / 2.0) * frame_h))))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        candidates.append(
            VehicleBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=round(score, 4),
                label=label,
            )
        )
    return nms_vehicle_boxes(candidates, iou_thresh=nms_iou)


class Yolo26Detector:
    """Runs YOLO26m ONNX vehicle detection on BGR frames."""

    def __init__(self, models_dir: Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        model_path = ensure_yolo26m_model(models_dir)
        self.providers = providers or onnx_providers()
        LOGGER.info("Loading %s with providers=%s", model_path.name, self.providers)
        self.session = ort.InferenceSession(str(model_path), providers=self.providers)
        self.input_name = self.session.get_inputs()[0].name
        self.active_provider = self.session.get_providers()[0]

    def detect(
        self,
        bgr_image: np.ndarray,
        *,
        conf_thresh: float = DETECTOR_CONF_THRESH,
        nms_iou: float = DETECTOR_NMS_IOU,
    ) -> list[VehicleBox]:
        if bgr_image is None or bgr_image.size == 0:
            return []
        frame_h, frame_w = bgr_image.shape[:2]
        resized = cv2.resize(
            bgr_image,
            (DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        logits, pred_boxes = self.session.run(None, {self.input_name: tensor})
        return decode_yolo26_outputs(
            logits,
            pred_boxes,
            frame_w,
            frame_h,
            conf_thresh=conf_thresh,
            nms_iou=nms_iou,
        )
