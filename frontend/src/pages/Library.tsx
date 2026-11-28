import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  fetchJson,
  formatClock,
  formatDuration,
  KIND_LABELS,
  type CalendarDay,
  type Library,
} from "../api";

const DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

function monthTitle(year: number, month: number): string {
  return new Date(year, month - 1, 1).toLocaleString("en-US", {
    month: "long",
    year: "numeric",
  });
}

function Calendar({
  year,
  month,
  days,
}: {
  year: number;
  month: number;
  days: CalendarDay[];
}) {
  const byDate = useMemo(
    () => Object.fromEntries(days.map((d) => [d.date, d])),
    [days]
  );
  const first = new Date(year, month - 1, 1);
  const daysInMonth = new Date(year, month, 0).getDate();
  // Monday-first offset.
  const lead = (first.getDay() + 6) % 7;
  const cells: (string | null)[] = [
    ...Array(lead).fill(null),
    ...Array.from({ length: daysInMonth }, (_, i) => {
      const dd = String(i + 1).padStart(2, "0");
      const mm = String(month).padStart(2, "0");
      return `${year}-${mm}-${dd}`;
    }),
  ];
  return (
    <div className="calendar">
      {DOW.map((label) => (
        <div key={label} className="dow">
          {label}
        </div>
      ))}
      {cells.map((date, index) => {
        if (date === null) return <div key={`e${index}`} className="cal-cell empty" />;
        const info = byDate[date];
        const dayNum = Number(date.slice(8));
        if (!info) {
          return (
            <div key={date} className="cal-cell">
              <span className="n">{dayNum}</span>
            </div>
          );
        }
        const kinds = Object.entries(info.kinds)
          .map(([kind, count]) => `${count} ${KIND_LABELS[kind] ?? kind}`)
          .join(", ");
        return (
          <Link key={date} to={`/day/${date}`} className="cal-cell has">
            <span className="n">{dayNum}</span>
            <div className="info">
              {info.video_sets} set{info.video_sets === 1 ? "" : "s"} ·{" "}
              {formatDuration(info.duration_sec)}
            </div>
            <div className="kinds">
              {kinds}
              {info.first_start ? ` · from ${formatClock(info.first_start)}` : ""}
            </div>
          </Link>
        );
      })}
    </div>
  );
}

export default function LibraryPage() {
  const { data: library, error } = useQuery<Library>({
    queryKey: ["library"],
    queryFn: () => fetchJson("/api/library"),
  });
  const [cursor, setCursor] = useState<{ year: number; month: number } | null>(null);

  const latestMonth = library?.months.at(-1);
  const shown =
    cursor ??
    (latestMonth
      ? { year: Number(latestMonth.slice(0, 4)), month: Number(latestMonth.slice(5)) }
      : null);

  const { data: days } = useQuery<CalendarDay[]>({
    queryKey: ["calendar", shown?.year, shown?.month],
    queryFn: () => fetchJson(`/api/calendar/${shown!.year}/${shown!.month}`),
    enabled: shown !== null,
  });

  if (error) return <div className="center error">{String(error)}</div>;
  if (!library) return <div className="center">Loading library…</div>;

  const step = (delta: number) => {
    if (!shown) return;
    const next = new Date(shown.year, shown.month - 1 + delta, 1);
    setCursor({ year: next.getFullYear(), month: next.getMonth() + 1 });
  };

  return (
    <>
      <h1>Library</h1>
      <div className="panel stat-row">
        <div className="stat">
          <b>{library.totals.video_sets}</b>
          <span>video sets</span>
        </div>
        <div className="stat">
          <b>{library.totals.files.toLocaleString()}</b>
          <span>clip files</span>
        </div>
        <div className="stat">
          <b>{library.totals.plates.toLocaleString()}</b>
          <span>plates</span>
        </div>
        <div className="stat">
          <b>{library.totals.detections.toLocaleString()}</b>
          <span>detections</span>
        </div>
        <div className="stat">
          <b>
            {library.first_day?.slice(0, 10) ?? "—"} → {library.last_day ?? "—"}
          </b>
          <span>date range</span>
        </div>
      </div>

      <h2>Sources</h2>
      <table className="plain">
        <thead>
          <tr>
            <th>Source</th>
            <th>Path</th>
            <th>Status</th>
            <th>Video sets</th>
            <th>Files</th>
            <th>Last scan</th>
          </tr>
        </thead>
        <tbody>
          {library.sources.map((source) => (
            <tr key={source.id}>
              <td>{source.label}</td>
              <td className="muted small">{source.path}</td>
              <td>{source.available ? "attached" : "missing"}</td>
              <td>{source.video_sets}</td>
              <td>{source.files.toLocaleString()}</td>
              <td className="muted">{source.last_scan_at?.slice(0, 16).replace("T", " ") ?? "never"}</td>
            </tr>
          ))}
        </tbody>
      </table>

      {shown && (
        <>
          <div className="cal-header">
            <button onClick={() => step(-1)}>‹</button>
            <span className="title">{monthTitle(shown.year, shown.month)}</span>
            <button onClick={() => step(1)}>›</button>
            <span className="muted small">
              months with footage: {library.months.join(", ")}
            </span>
          </div>
          <Calendar year={shown.year} month={shown.month} days={days ?? []} />
        </>
      )}
    </>
  );
}
