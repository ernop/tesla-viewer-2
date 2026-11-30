import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import {
  fetchJson,
  formatDuration,
  KIND_LABELS,
  postJson,
  type VehicleScanQueued,
  type VehicleTrackInfo,
  type VideoSetDetail,
} from "../api";

function vehicleTitle(v: VehicleTrackInfo): string {
  if (!v.identifiable || !v.make || v.make.toLowerCase() === "unknown") {
    return `Unidentified ${v.detector_label}`;
  }
  return [v.make, v.model].filter(Boolean).join(" ");
}

function vehicleSubmeta(v: VehicleTrackInfo): string {
  const parts = [v.year_range, v.generation, v.trim].filter(Boolean);
  return parts.join(" · ");
}

export default function VideoSetPage() {
  const { id } = useParams<{ id: string }>();
  const queryClient = useQueryClient();
  const [makeFilter, setMakeFilter] = useState<string>("");
  const [actionMsg, setActionMsg] = useState<string>("");
  const [actionErr, setActionErr] = useState<string>("");

  const { data: set, error } = useQuery<VideoSetDetail>({
    queryKey: ["set", id],
    queryFn: () => fetchJson(`/api/videosets/${id}`),
    enabled: Boolean(id),
    refetchInterval: (query) => {
      const st = query.state.data?.vehicle_scan_state;
      return st === "queued" || st === "running" ? 4000 : false;
    },
  });

  const scanMutation = useMutation({
    mutationFn: () => postJson<VehicleScanQueued>(`/api/videosets/${id}/scan-vehicles`),
    onMutate: () => {
      setActionErr("");
      setActionMsg("");
    },
    onSuccess: (res) => {
      setActionMsg(
        res.created
          ? `Vehicle scan queued (job #${res.job_id}).`
          : `Vehicle scan already ${res.vehicle_scan_state} (job #${res.job_id}).`,
      );
      void queryClient.invalidateQueries({ queryKey: ["set", id] });
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
    onError: (err: Error) => {
      setActionErr(err.message || "Could not queue vehicle scan.");
    },
  });

  if (error) return <div className="center error">{String(error)}</div>;
  if (!set) return <div className="center">Loading video set…</div>;

  const day = set.start.slice(0, 10);
  const place = [set.city, set.street].filter(Boolean).join(", ");
  const summary = set.vehicle_summary;
  const filteredVehicles = makeFilter
    ? set.vehicles.filter((v) =>
        makeFilter === "__unidentified__"
          ? !v.identifiable || !v.make || v.make.toLowerCase() === "unknown"
          : v.make === makeFilter,
      )
    : set.vehicles;
  const isScanning =
    set.vehicle_scan_state === "queued" || set.vehicle_scan_state === "running";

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
        Synchronized playback arrives in the next milestone; vehicles, plates, and files
        below link through the whole history.
      </p>

      <div className="section-head">
        <h2>
          Vehicles seen ({summary.total_vehicles})
          {summary.identified_vehicles > 0 && (
            <span className="muted small">
              {" · "}
              {summary.identified_vehicles} identified across {summary.distinct_makes} makes
              {summary.unidentified_vehicles > 0
                ? `, ${summary.unidentified_vehicles} unidentified`
                : ""}
            </span>
          )}
        </h2>
        <button
          type="button"
          className="btn"
          disabled={scanMutation.isPending || isScanning}
          onClick={() => scanMutation.mutate()}
        >
          {isScanning
            ? `Vehicle scan: ${set.vehicle_scan_state}…`
            : set.vehicle_scan_state === "complete"
              ? "Rescan vehicles"
              : "Scan vehicles"}
        </button>
      </div>

      {actionMsg && <div className="notice ok">{actionMsg}</div>}
      {(actionErr || set.vehicle_scan_state === "failed") && (
        <div className="notice err">
          <span>
            {actionErr || "Previous vehicle scan failed."}
          </span>
          <button
            type="button"
            className="btn small"
            disabled={scanMutation.isPending}
            onClick={() => scanMutation.mutate()}
          >
            Retry vehicle scan
          </button>
        </div>
      )}

      {summary.by_make.length > 0 && (
        <div className="panel" style={{ marginBottom: "0.9rem" }}>
          <table className="plain vehicle-breakdown">
            <thead>
              <tr>
                <th>Make</th>
                <th>Count</th>
                <th>Share</th>
                <th>Models &amp; Years</th>
              </tr>
            </thead>
            <tbody>
              {summary.by_make.map((bucket) => {
                const selected = makeFilter === bucket.make;
                return (
                  <tr
                    key={bucket.make}
                    className={selected ? "selected-row" : "clickable-row"}
                    onClick={() =>
                      setMakeFilter((cur) => (cur === bucket.make ? "" : bucket.make))
                    }
                  >
                    <td>
                      <b>{bucket.make}</b>
                    </td>
                    <td>{bucket.count}</td>
                    <td className="muted">{bucket.share_pct}%</td>
                    <td className="small">
                      {bucket.models.map((m, idx) => {
                        const yrs = m.year_ranges
                          .filter((y) => y.years !== "unknown years")
                          .map((y) => `${y.years}×${y.count}`)
                          .join(", ");
                        return (
                          <span key={m.model}>
                            {idx > 0 ? " · " : ""}
                            {m.model} ({m.count}
                            {yrs ? `: ${yrs}` : ""})
                          </span>
                        );
                      })}
                    </td>
                  </tr>
                );
              })}
              {summary.unidentified_vehicles > 0 && (
                <tr
                  className={
                    makeFilter === "__unidentified__" ? "selected-row" : "clickable-row"
                  }
                  onClick={() =>
                    setMakeFilter((cur) =>
                      cur === "__unidentified__" ? "" : "__unidentified__",
                    )
                  }
                >
                  <td className="muted">Unidentified</td>
                  <td>{summary.unidentified_vehicles}</td>
                  <td className="muted">
                    {summary.total_vehicles
                      ? `${Math.round((1000 * summary.unidentified_vehicles) / summary.total_vehicles) / 10}%`
                      : "0%"}
                  </td>
                  <td className="muted small">Low-res, blurred, or occluded</td>
                </tr>
              )}
            </tbody>
          </table>
          {makeFilter && (
            <div style={{ marginTop: "0.5rem" }}>
              <button
                type="button"
                className="btn small"
                onClick={() => setMakeFilter("")}
              >
                Show all ({summary.total_vehicles})
              </button>
            </div>
          )}
        </div>
      )}

      {set.vehicles.length === 0 ? (
        <div className="muted">
          {set.vehicle_scan_state === "complete"
            ? "No vehicles were tracked."
            : `Vehicle scan: ${set.vehicle_scan_state}`}
        </div>
      ) : (
        <div className="plate-grid">
          {filteredVehicles.map((v) => {
            const sub = vehicleSubmeta(v);
            return (
              <div key={v.id} className="plate-card vehicle-card">
                {v.crop_url ? (
                  <img className="veh" src={v.crop_url} loading="lazy" alt="" />
                ) : (
                  <div className="veh" />
                )}
                <div className="body">
                  <div className="text">{vehicleTitle(v)}</div>
                  {sub && <div className="small">{sub}</div>}
                  <div className="meta">
                    {[
                      v.color,
                      v.body_type !== "unknown" ? v.body_type : "",
                      `${Math.round(v.confidence * 100)}%`,
                      `at ${formatDuration(v.best_elapsed_ms / 1000)}`,
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </div>
                  {v.plate_text && (
                    <div style={{ marginTop: "4px" }}>
                      <Link to={`/plate/${v.plate_text}`} className="badge plates">
                        Plate {v.plate_text}
                      </Link>
                    </div>
                  )}
                  {v.visual_cues && (
                    <div className="muted small cues">{v.visual_cues}</div>
                  )}
                  {v.error && <div className="error small">{v.error}</div>}
                </div>
              </div>
            );
          })}
        </div>
      )}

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
