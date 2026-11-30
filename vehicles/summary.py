"""Aggregation rollups for VehicleTrack detections in a VideoSet."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable


def _get(item, field: str, default=None):
    if isinstance(item, dict):
        return item.get(field, default)
    return getattr(item, field, default)


def _year_range_str(item) -> str:
    label = _get(item, "year_range_label")
    if label:
        return str(label)
    ymin = _get(item, "year_min")
    ymax = _get(item, "year_max")
    if ymin and ymax:
        return str(ymin) if ymin == ymax else f"{ymin}-{ymax}"
    if ymin:
        return str(ymin)
    if ymax:
        return str(ymax)
    return ""


def build_vehicle_summary(tracks: Iterable) -> dict:
    """Aggregate tracked vehicles by make, model, year range, body type, and color."""
    items = list(tracks)
    total = len(items)
    identified = 0
    unidentified = 0
    classifier_models: set[str] = set()

    make_counts: Counter[str] = Counter()
    model_counts: dict[str, Counter[str]] = defaultdict(Counter)
    year_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    body_counts: Counter[str] = Counter()
    color_counts: Counter[str] = Counter()

    for item in items:
        clf_model = str(_get(item, "classifier_model") or "").strip()
        if clf_model:
            classifier_models.add(clf_model)

        body = str(_get(item, "body_type") or "").strip().lower()
        if body and body != "unknown":
            body_counts[body] += 1

        color = str(_get(item, "color") or "").strip().lower()
        if color and color != "unknown":
            color_counts[color] += 1

        is_id = bool(_get(item, "identifiable"))
        make = str(_get(item, "make") or "").strip()
        model = str(_get(item, "model") or "").strip() or "(unspecified model)"
        if not is_id or not make or make.lower() == "unknown":
            unidentified += 1
            continue

        identified += 1
        make_counts[make] += 1
        model_counts[make][model] += 1
        yr = _year_range_str(item) or "unknown years"
        year_counts[(make, model)][yr] += 1

    by_make = []
    for make, count in sorted(make_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        models_out = []
        for model_name, m_count in sorted(
            model_counts[make].items(), key=lambda kv: (-kv[1], kv[0])
        ):
            yr_out = [
                {"years": yr, "count": y_count}
                for yr, y_count in sorted(
                    year_counts[(make, model_name)].items(),
                    key=lambda kv: (-kv[1], kv[0]),
                )
            ]
            models_out.append(
                {
                    "model": model_name,
                    "count": m_count,
                    "year_ranges": yr_out,
                }
            )
        share_pct = round((100.0 * count / total), 1) if total else 0.0
        by_make.append(
            {
                "make": make,
                "count": count,
                "share_pct": share_pct,
                "models": models_out,
            }
        )

    return {
        "total_vehicles": total,
        "identified_vehicles": identified,
        "unidentified_vehicles": unidentified,
        "distinct_makes": len(by_make),
        "classifier_models": sorted(classifier_models),
        "by_make": by_make,
        "by_body_type": [
            {"body_type": b, "count": c}
            for b, c in sorted(body_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        "by_color": [
            {"color": col, "count": c}
            for col, c in sorted(color_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
    }
