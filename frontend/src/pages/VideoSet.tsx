import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import {
  fetchJson,
  formatDuration,
  KIND_LABELS,
  type VideoSetDetail,
} from "../api";

export default function VideoSetPage() {
  const { id } = useParams<{ id: string }>();
  const { data: set, error } = useQuery<VideoSetDetail>({
    queryKey: ["set", id],
    queryFn: () => fetchJson(`/api/videosets/${id}`),
    enabled: Boolean(id),
  });

  if (error) return <div className="center error">{String(error)}</div>;
  if (!set) return <div className="center">Loading video set…</div>;

  const day = set.start.slice(0, 10);
  const place = [set.city, set.street].filter(Boolean).join(", ");

  return (
    <>
      <h1>
        <Link to="/">Library</Link> / <Link to={`/day/${day}`}>{day}</Link> /{" "}
        {KIND_LABELS[set.kind] ?? set.kind} {set.start.slice(11, 19)}
      </h1>

      <div className="panel stat-row">
        <div className="stat">
          <b>{formatDuration(set.duration_sec)}</b>
          <span>duration</span>
        </div>
        <div className="stat">
          <b>{set.cameras.join(", ")}</b>
          <span>cameras</span>
        </div>
        <div className="stat">
          <b>{place || "unknown"}</b>
          <span>
            place
            {set.latitude !== null && set.longitude !== null && (
              <>
                {" · "}
                <a
                  href={`https://www.openstreetmap.org/?mlat=${set.latitude}&mlon=${set.longitude}#map=17/${set.latitude}/${set.longitude}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  map
                </a>
              </>
            )}
          </span>
        </div>
        <div className="stat">
          <b>{set.source_label}</b>
          <span>source</span>
        </div>
        {set.reason && (
          <div className="stat">
            <b>{set.reason}</b>
            <span>event reason</span>
          </div>
        )}
      </div>

      <p className="muted small">
        Synchronized playback arrives in the next milestone; plates and files
        below already link through the whole history.
      </p>

      <h2>Plates seen ({set.sightings.length})</h2>
      {set.sightings.length === 0 && (
        <div className="muted">
          {set.plate_scan_state === "complete"
            ? "No plates were detected."
            : `Plate scan: ${set.plate_scan_state}`}
        </div>
      )}
      <div className="plate-grid">
        {set.sightings.map((sighting) => (
          <Link
            key={sighting.plate_text}
            to={`/plate/${sighting.plate_text}`}
            className="plate-card"
          >
            {sighting.vehicle_url ? (
              <img className="veh" src={sighting.vehicle_url} loading="lazy" alt="" />
            ) : (
              <div className="veh" />
            )}
            <div className="body">
              <span className="text">{sighting.plate_text}</span>
              {sighting.crop_url && (
                <img className="crop" src={sighting.crop_url} loading="lazy" alt="" />
              )}
              <div className="meta">
                {sighting.jurisdiction_code || "??"} · {sighting.hit_count} hit
                {sighting.hit_count === 1 ? "" : "s"} · at{" "}
                {formatDuration(sighting.first_elapsed_ms / 1000)}
              </div>
            </div>
          </Link>
        ))}
      </div>

      <h2>Files ({set.files.length})</h2>
      <table className="plain">
        <thead>
          <tr>
            <th>Camera</th>
            <th>Start</th>
            <th>Duration</th>
            <th>State</th>
          </tr>
        </thead>
        <tbody>
          {set.files.map((file) => (
            <tr key={file.id}>
              <td>{file.camera}</td>
              <td>{file.stamp.slice(11, 19)}</td>
              <td>{formatDuration(file.duration_sec)}</td>
              <td className="muted">
                {file.missing ? "missing" : file.damaged ? "damaged" : "ok"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}
