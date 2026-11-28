import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { fetchJson, formatDate, type PlatePage } from "../api";

const REVIEW_OPTIONS = [
  ["", "All statuses"],
  ["auto", "Automatic"],
  ["verified", "Verified"],
  ["needs_review", "Needs review"],
  ["rejected", "Rejected"],
];

const SORT_OPTIONS = [
  ["-last_seen", "Last seen"],
  ["-sighting_count", "Most sightings"],
  ["-detection_count", "Most detections"],
  ["-first_seen", "Newest first seen"],
  ["text", "Plate text"],
];

export default function PlatesPage() {
  const [search, setSearch] = useState("");
  const [jurisdiction, setJurisdiction] = useState("");
  const [review, setReview] = useState("");
  const [sort, setSort] = useState("-last_seen");
  const [page, setPage] = useState(1);

  const params = new URLSearchParams({
    q: search,
    jurisdiction,
    review,
    sort,
    page: String(page),
    page_size: "60",
  });
  const { data, error, isFetching } = useQuery<PlatePage>({
    queryKey: ["plates", search, jurisdiction, review, sort, page],
    queryFn: () => fetchJson(`/api/plates?${params}`),
    placeholderData: keepPreviousData,
  });

  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;

  const resetPage = () => setPage(1);

  return (
    <>
      <h1>Plates {data && <span className="muted">({data.total.toLocaleString()})</span>}</h1>
      <div className="filters">
        <input
          placeholder="Search plate text…"
          value={search}
          onChange={(event) => {
            setSearch(event.target.value);
            resetPage();
          }}
        />
        <input
          placeholder="State code (e.g. CA) or 'unclassified'"
          value={jurisdiction}
          onChange={(event) => {
            setJurisdiction(event.target.value.trim());
            resetPage();
          }}
          style={{ width: "16rem" }}
        />
        <select
          value={review}
          onChange={(event) => {
            setReview(event.target.value);
            resetPage();
          }}
        >
          {REVIEW_OPTIONS.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
        <select value={sort} onChange={(event) => { setSort(event.target.value); resetPage(); }}>
          {SORT_OPTIONS.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </div>

      {error && <div className="center error">{String(error)}</div>}
      {!data && !error && <div className="center">Loading plates…</div>}

      {data && (
        <>
          <div className="plate-grid" style={{ opacity: isFetching ? 0.6 : 1 }}>
            {data.items.map((plate) => (
              <Link key={plate.text} to={`/plate/${plate.text}`} className="plate-card">
                {plate.vehicle_url ? (
                  <img className="veh" src={plate.vehicle_url} loading="lazy" alt="" />
                ) : (
                  <div className="veh" />
                )}
                <div className="body">
                  <span className="text">{plate.text}</span>
                  {plate.crop_url && (
                    <img className="crop" src={plate.crop_url} loading="lazy" alt="" />
                  )}
                  <div className="meta">
                    {plate.jurisdiction_code || "unclassified"}
                    {plate.jurisdiction_code &&
                      ` ${Math.round(plate.jurisdiction_confidence * 100)}%`}{" "}
                    · {plate.sighting_count} set
                    {plate.sighting_count === 1 ? "" : "s"} · {plate.detection_count} det
                  </div>
                  <div className="meta">last {formatDate(plate.last_seen)}</div>
                </div>
              </Link>
            ))}
          </div>
          <div className="pagination">
            <button disabled={page <= 1} onClick={() => setPage(page - 1)}>
              ‹ Prev
            </button>
            <span className="muted">
              page {data.page} / {totalPages}
            </span>
            <button disabled={page >= totalPages} onClick={() => setPage(page + 1)}>
              Next ›
            </button>
          </div>
        </>
      )}
    </>
  );
}
