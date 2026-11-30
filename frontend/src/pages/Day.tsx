import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import {
  fetchJson,
  formatClock,
  formatDuration,
  KIND_LABELS,
  type VideoSetSummary,
} from "../api";

export default function DayPage() {
  const { date } = useParams<{ date: string }>();
  const { data: sets, error } = useQuery<VideoSetSummary[]>({
    queryKey: ["day", date],
    queryFn: () => fetchJson(`/api/days/${date}`),
    enabled: Boolean(date),
  });

  if (error) return <div className="center error">{String(error)}</div>;
  if (!sets) return <div className="center">Loading day…</div>;

  return (
    <>
      <h1>
        <Link to="/">Library</Link> / {date}
      </h1>
      {sets.length === 0 && <div className="center">No footage this day.</div>}
      <div className="set-list">
        {sets.map((set) => (
          <Link key={set.id} to={`/set/${set.id}`} className="set-card">
            <span className="time">{formatClock(set.start)}</span>
            <span className={`kind ${set.kind}`}>{KIND_LABELS[set.kind] ?? set.kind}</span>
            <span className="muted">{formatDuration(set.duration_sec)}</span>
            <span className="place">
              {[set.city, set.street].filter(Boolean).join(", ") || "unknown place"}
              {set.reason ? ` · ${set.reason}` : ""}
            </span>
            <span className="badge">{set.cameras.length} cams</span>
            {set.vehicle_count > 0 && (
              <span className="badge">{set.vehicle_count} vehicles</span>
            )}
            {set.plate_count > 0 ? (
              <span className="badge plates">{set.plate_count} plates</span>
            ) : (
              <span className="badge">{set.plate_scan_state}</span>
            )}
          </Link>
        ))}
      </div>
    </>
  );
}
