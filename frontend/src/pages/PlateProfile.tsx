import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  fetchJson,
  formatDuration,
  KIND_LABELS,
  type Detection,
  type PlateProfile,
} from "../api";

const REVIEW_LABELS: Record<string, string> = {
  auto: "automatic",
  verified: "verified",
  needs_review: "needs review",
  rejected: "rejected",
};

function FrameWithBox({ detection }: { detection: Detection }) {
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const [x1, y1, x2, y2] = detection.bbox;
  const src = detection.frame_url ?? detection.vehicle_url;
  if (!src) return null;
  // Percentage coordinates keep the box glued to the image at any display size.
  const box = size
    ? {
        left: `${(100 * x1) / size.w}%`,
        top: `${(100 * y1) / size.h}%`,
        width: `${(100 * (x2 - x1)) / size.w}%`,
        height: `${(100 * (y2 - y1)) / size.h}%`,
      }
    : null;
  return (
    <a className="frame-box" href={src} target="_blank" rel="noreferrer">
      <img
        src={src}
        alt="full frame"
        onLoad={(event) => {
          const img = event.currentTarget;
          setSize({ w: img.naturalWidth, h: img.naturalHeight });
        }}
      />
      {box && detection.frame_url && <span className="bbox" style={box} />}
    </a>
  );
}

function DetectionInspector({ detections }: { detections: Detection[] }) {
  const [selectedId, setSelectedId] = useState(detections[0]?.id);
  useEffect(() => setSelectedId(detections[0]?.id), [detections]);
  const detection =
    detections.find((d) => d.id === selectedId) ?? detections[0];
  if (!detection) return null;
  const [x1, y1, x2, y2] = detection.bbox;
  return (
    <>
      <h2>
        Detection inspector ({detections.length} detection
        {detections.length === 1 ? "" : "s, best first"})
      </h2>
      <div className="inspector panel">
        <div className="inspector-main">
          <div className="inspector-crop">
            {detection.crop_url && (
              <img className="bigcrop" src={detection.crop_url} alt="plate pixels" />
            )}
            <div className="meta small muted">
              raw pixels {x2 - x1}×{y2 - y1} · read “{detection.raw_text}” · OCR{" "}
              {Math.round(detection.ocr_confidence * 100)}% · detect{" "}
              {Math.round(detection.detect_confidence * 100)}% ·{" "}
              {detection.quality_level} (score{" "}
              {detection.quality_score.toFixed(2)})
            </div>
            <div className="meta small muted">
              {detection.camera} camera ·{" "}
              {detection.wall_time.slice(0, 19).replace("T", " ")} · at{" "}
              {formatDuration(detection.elapsed_ms / 1000)} in{" "}
              <Link to={`/set/${detection.video_set_id}`}>
                video set #{detection.video_set_id}
              </Link>
            </div>
          </div>
          <FrameWithBox detection={detection} />
        </div>
        {detections.length > 1 && (
          <div className="detection-strip">
            {detections.map((d) => (
              <button
                key={d.id}
                className={d.id === detection.id ? "selected" : ""}
                onClick={() => setSelectedId(d.id)}
                title={`${d.raw_text} · ${d.quality_level} · ${Math.round(
                  d.ocr_confidence * 100
                )}%`}
              >
                {d.crop_url ? <img src={d.crop_url} loading="lazy" alt="" /> : d.raw_text}
              </button>
            ))}
          </div>
        )}
      </div>
    </>
  );
}

export default function PlateProfilePage() {
  const { text } = useParams<{ text: string }>();
  const { data: plate, error } = useQuery<PlateProfile>({
    queryKey: ["plate", text],
    queryFn: () => fetchJson(`/api/plates/${text}`),
    enabled: Boolean(text),
  });

  if (error) return <div className="center error">{String(error)}</div>;
  if (!plate) return <div className="center">Loading plate…</div>;

  return (
    <>
      <h1>
        <Link to="/plates">Plates</Link> / {plate.text}
      </h1>

      <div className="profile-head">
        <div className="images">
          {plate.vehicle_url && (
            <img className="vehicle" src={plate.vehicle_url} alt="vehicle" />
          )}
          {plate.crop_url && <img className="crop" src={plate.crop_url} alt="plate crop" />}
        </div>
        <dl className="profile-facts panel">
          <dt>Jurisdiction</dt>
          <dd>
            {plate.jurisdiction_code
              ? `${plate.jurisdiction_name} (${plate.jurisdiction_code}) · ${Math.round(
                  plate.jurisdiction_confidence * 100
                )}%`
              : "unclassified"}
          </dd>
          {plate.series_label && (
            <>
              <dt>Series</dt>
              <dd>
                {plate.series_label}
                {plate.series_kind ? ` · ${plate.series_kind}` : ""}
              </dd>
            </>
          )}
          {plate.alternatives.length > 0 && (
            <>
              <dt>Alternatives</dt>
              <dd className="muted">
                {plate.alternatives
                  .slice(0, 4)
                  .map(
                    (alt) => `${alt.code} ${Math.round((alt.confidence ?? 0) * 100)}%`
                  )
                  .join(", ")}
              </dd>
            </>
          )}
          <dt>Review</dt>
          <dd>{REVIEW_LABELS[plate.review_status] ?? plate.review_status}</dd>
          <dt>Seen</dt>
          <dd>
            {plate.sighting_count} video set{plate.sighting_count === 1 ? "" : "s"} on{" "}
            {plate.distinct_days} day{plate.distinct_days === 1 ? "" : "s"} ·{" "}
            {plate.detection_count} detection{plate.detection_count === 1 ? "" : "s"}
          </dd>
          <dt>First / last</dt>
          <dd>
            {plate.first_seen?.slice(0, 16).replace("T", " ") ?? "—"} →{" "}
            {plate.last_seen?.slice(0, 16).replace("T", " ") ?? "—"}
          </dd>
          {plate.places.length > 0 && (
            <>
              <dt>Places</dt>
              <dd>{plate.places.slice(0, 5).join(" · ")}</dd>
            </>
          )}
          <dt>Admin</dt>
          <dd>
            <a
              href={`/admin/plates/plate/?q=${plate.text}`}
              target="_blank"
              rel="noreferrer"
            >
              open in admin
            </a>
          </dd>
        </dl>
      </div>

      <DetectionInspector detections={plate.detections} />

      <h2>Sighting history ({plate.events.length})</h2>
      <div className="event-list">
        {plate.events.map((event) => (
          <Link
            key={event.video_set_id}
            to={`/set/${event.video_set_id}`}
            className="event-row"
          >
            {event.crop_url && <img src={event.crop_url} loading="lazy" alt="" />}
            <span className="when">{event.start.slice(0, 16).replace("T", " ")}</span>
            <span className={`kind ${event.kind}`}>
              {KIND_LABELS[event.kind] ?? event.kind}
            </span>
            <span className="place">
              {[event.city, event.street].filter(Boolean).join(", ") || "unknown place"}
            </span>
            <span className="badge">
              {event.hit_count} hit{event.hit_count === 1 ? "" : "s"} · at{" "}
              {formatDuration(event.first_elapsed_ms / 1000)}
            </span>
          </Link>
        ))}
      </div>
    </>
  );
}
