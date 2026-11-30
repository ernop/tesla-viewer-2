from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from django.test import Client, TestCase

from jobs.models import Job
from library.models import MediaSource, VideoFile, VideoSet
from plates.models import Plate
from vehicles.classifiers import (
    OllamaVLMClassifier,
    normalize_vehicle_attrs,
    parse_vlm_response,
)
from vehicles.detector import VehicleBox
from vehicles.models import VehicleTrack
from vehicles.summary import build_vehicle_summary
from vehicles.tracker import TrackObservation, VehicleTracker, match_track_to_plate


class TrackerTests(TestCase):
    def test_continuity_side_by_side_and_fast_foreground_association(self):
        tracker = VehicleTracker(2896, 1876, save_crops=False)

        # Frame 0: two distinct cars side-by-side + one fast foreground car + one tiny speck
        tracker.update(
            [
                VehicleBox(300, 800, 500, 960, 0.90, "car"),
                VehicleBox(1400, 820, 1620, 980, 0.88, "car"),
                VehicleBox(2100, 850, 2600, 1250, 0.95, "car"),
                VehicleBox(1100, 850, 1140, 880, 0.70, "car"),  # too small
            ],
            elapsed_ms=0,
            local_ms=0,
            video_file_id=1,
        )
        # Frame 1 (250ms later): fast foreground car shifts ~260px horizontally (low IoU, center-dist catch)
        tracker.update(
            [
                VehicleBox(305, 802, 505, 962, 0.91, "car"),
                VehicleBox(1405, 822, 1625, 982, 0.87, "truck"),  # COCO car/truck flicker
                VehicleBox(2360, 860, 2860, 1260, 0.94, "car"),
                VehicleBox(1100, 850, 1140, 880, 0.70, "car"),
            ],
            elapsed_ms=250,
            local_ms=250,
            video_file_id=1,
        )
        tracks = tracker.finalize()
        self.assertEqual(len(tracks), 3)
        self.assertEqual([t.frame_count for t in tracks], [2, 2, 2])

    def test_barrier_sliver_dropped_while_long_distant_kept(self):
        tracker = VehicleTracker(2896, 1876, save_crops=False)
        # Flat rooftop sliver: w=240, h=70 (aspect=3.43 > 2.0, h < 112px), 3 frames -> dropped
        for step in range(3):
            tracker.update(
                [VehicleBox(100 + step * 20, 820, 340 + step * 20, 890, 0.80, "car")],
                elapsed_ms=step * 250,
                local_ms=step * 250,
                video_file_id=1,
            )
        # Long distant car: w=120, h=85 (h >= 0.040*1876=75px, aspect=1.41), 5 frames -> kept
        for step in range(5):
            tracker.update(
                [VehicleBox(1200, 830, 1320, 915, 0.75, "car")],
                elapsed_ms=1000 + step * 250,
                local_ms=1000 + step * 250,
                video_file_id=1,
            )
        tracks = tracker.finalize()
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].frame_count, 5)


class ClassifierNormalizationTests(TestCase):
    def test_normalize_aliases_and_year_swap(self):
        attrs = normalize_vehicle_attrs(
            {
                "visual_cues": "VW emblem on trunk",
                "identifiable": True,
                "view_angle": "rear",
                "body_type": "sedan",
                "color": "Silver",
                "make": "vw",
                "model": "Volkswagen id4",
                "generation": "Mk1",
                "year_min": 2024,
                "year_max": 2021,
                "trim": "",
                "confidence": 1.2,
            }
        )
        self.assertEqual(attrs["make"], "Volkswagen")
        self.assertEqual(attrs["model"], "ID.4")
        self.assertEqual(attrs["year_min"], 2021)
        self.assertEqual(attrs["year_max"], 2024)
        self.assertEqual(attrs["confidence"], 1.0)
        self.assertEqual(attrs["color"], "silver")

    def test_unidentifiable_clears_make_model(self):
        attrs = normalize_vehicle_attrs(
            {
                "visual_cues": "Blurred behind barrier",
                "identifiable": False,
                "view_angle": "unknown",
                "body_type": "unknown",
                "color": "blue",
                "make": "Tesla",
                "model": "Model 3",
                "year_min": 2020,
                "year_max": 2023,
                "confidence": 0.2,
            }
        )
        self.assertFalse(attrs["identifiable"])
        self.assertEqual(attrs["make"], "Unknown")
        self.assertEqual(attrs["model"], "")
        self.assertIsNone(attrs["year_min"])

    def test_strict_schema_rejects_invalid_json_or_missing_keys(self):
        with self.assertRaises(ValueError):
            parse_vlm_response("not json")
        with self.assertRaises(ValueError):
            parse_vlm_response(json.dumps({"make": "Tesla"}))
        with self.assertRaises(ValueError):
            parse_vlm_response(
                json.dumps(
                    {
                        "visual_cues": "x",
                        "identifiable": "yes",
                        "view_angle": "rear",
                        "body_type": "sedan",
                        "color": "black",
                        "make": "Tesla",
                        "model": "Model 3",
                        "confidence": 0.9,
                    }
                )
            )


class PlateLinkingSummaryAndApiTests(TestCase):
    def setUp(self):
        self.source = MediaSource.objects.create(path="/tmp/test-src", label="Test")
        self.video_set = VideoSet.objects.create(
            source=self.source,
            kind=VideoSet.Kind.SAVED,
            key="saved:test",
            start=datetime(2026, 1, 14, 9, 33, 34),
            duration_sec=160.0,
            city="Mountain View",
            street="CA-85 N",
        )
        VideoFile.objects.create(
            video_set=self.video_set,
            path="/tmp/test-src/clip-front.mp4",
            camera="front",
            stamp=datetime(2026, 1, 14, 9, 33, 34),
            duration_sec=60.0,
        )
        self.plate = Plate.objects.create(text="WEBNERD")

    def test_plate_matching_spatial_temporal(self):
        obs = [
            TrackObservation(
                elapsed_ms=1000,
                local_ms=1000,
                video_file_id=1,
                bbox=(400, 700, 900, 1100),
                confidence=0.9,
                sharpness=200.0,
                crop_score=100.0,
                label="car",
            )
        ]
        # Inside box and within 500ms -> matches
        matched = match_track_to_plate(
            obs,
            [
                {
                    "plate_id": self.plate.pk,
                    "elapsed_ms": 1250,
                    "bbox_x1": 600,
                    "bbox_y1": 900,
                    "bbox_x2": 700,
                    "bbox_y2": 940,
                    "quality_score": 0.9,
                }
            ],
        )
        self.assertEqual(matched, self.plate.pk)

        # Outside box -> None
        missed = match_track_to_plate(
            obs,
            [
                {
                    "plate_id": self.plate.pk,
                    "elapsed_ms": 1250,
                    "bbox_x1": 1500,
                    "bbox_y1": 900,
                    "bbox_x2": 1600,
                    "bbox_y2": 940,
                    "quality_score": 0.9,
                }
            ],
        )
        self.assertIsNone(missed)

    def test_summary_and_api_endpoints(self):
        now = datetime(2026, 1, 14, 9, 33, 34)
        VehicleTrack.objects.create(
            video_set=self.video_set,
            plate=self.plate,
            camera="front",
            track_number=1,
            detector_label="car",
            first_elapsed_ms=0,
            last_elapsed_ms=3000,
            best_elapsed_ms=1000,
            first_wall_time=now,
            last_wall_time=now,
            frame_count=12,
            classifier_model="gemma4:31b",
            identifiable=True,
            make="Tesla",
            model="Model 3",
            year_min=2018,
            year_max=2023,
            body_type="sedan",
            color="black",
            confidence=0.95,
            visual_cues="Tesla badge",
        )
        VehicleTrack.objects.create(
            video_set=self.video_set,
            camera="front",
            track_number=2,
            detector_label="car",
            first_elapsed_ms=2000,
            last_elapsed_ms=4000,
            best_elapsed_ms=3000,
            first_wall_time=now,
            last_wall_time=now,
            frame_count=8,
            classifier_model="gemma4:31b",
            identifiable=True,
            make="Tesla",
            model="Model Y",
            year_min=2020,
            year_max=2024,
            body_type="suv",
            color="white",
            confidence=0.92,
            visual_cues="Tesla SUV",
        )
        VehicleTrack.objects.create(
            video_set=self.video_set,
            camera="front",
            track_number=3,
            detector_label="car",
            first_elapsed_ms=5000,
            last_elapsed_ms=6000,
            best_elapsed_ms=5500,
            first_wall_time=now,
            last_wall_time=now,
            frame_count=4,
            classifier_model="gemma4:31b",
            identifiable=False,
            make="Unknown",
            model="",
            body_type="unknown",
            color="gray",
            confidence=0.2,
            visual_cues="Too blurry",
        )

        summary = build_vehicle_summary(self.video_set.vehicle_tracks.all())
        self.assertEqual(summary["total_vehicles"], 3)
        self.assertEqual(summary["identified_vehicles"], 2)
        self.assertEqual(summary["unidentified_vehicles"], 1)
        self.assertEqual(summary["distinct_makes"], 1)
        self.assertEqual(summary["by_make"][0]["make"], "Tesla")
        self.assertEqual(summary["by_make"][0]["count"], 2)

        client = Client()
        resp = client.get(f"/api/videosets/{self.video_set.pk}")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["vehicle_count"], 3)
        self.assertEqual(data["vehicle_summary"]["by_make"][0]["make"], "Tesla")
        self.assertEqual(data["vehicles"][0]["plate_text"], "WEBNERD")

        post_ok = client.post(f"/api/videosets/{self.video_set.pk}/scan-vehicles")
        self.assertEqual(post_ok.status_code, 200)
        self.assertTrue(post_ok.json()["created"])
        self.assertEqual(Job.objects.filter(type=Job.Type.VEHICLE_SCAN).count(), 1)

        post_404 = client.post("/api/videosets/999999/scan-vehicles")
        self.assertEqual(post_404.status_code, 404)
        self.assertEqual(post_404.json()["error_code"], "video_set_not_found")

        # VideoSet without front camera -> 400
        no_front = VideoSet.objects.create(
            source=self.source,
            kind=VideoSet.Kind.SAVED,
            key="saved:nofront",
            start=now,
            duration_sec=10.0,
        )
        post_400 = client.post(f"/api/videosets/{no_front.pk}/scan-vehicles")
        self.assertEqual(post_400.status_code, 400)
        self.assertEqual(post_400.json()["error_code"], "no_front_camera")

    def test_gpu_gate_checksum(self):
        vdir = Path(__file__).resolve().parent
        expected = (vdir / "gpu.sha256").read_text(encoding="utf-8").split()[0]
        actual = hashlib.sha256((vdir / "gpu.py").read_bytes()).hexdigest()
        self.assertEqual(actual, expected)
        self.assertTrue(callable(OllamaVLMClassifier))
