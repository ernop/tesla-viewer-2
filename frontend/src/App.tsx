import { useQuery } from "@tanstack/react-query";
import { NavLink, Route, Routes } from "react-router-dom";
import { fetchJson, type JobsSummary } from "./api";
import DayPage from "./pages/Day";
import LibraryPage from "./pages/Library";
import PlateProfilePage from "./pages/PlateProfile";
import PlatesPage from "./pages/Plates";
import VideoSetPage from "./pages/VideoSet";

function JobsIndicator() {
  const { data } = useQuery<JobsSummary>({
    queryKey: ["jobs"],
    queryFn: () => fetchJson("/api/jobs/summary"),
    refetchInterval: (query) =>
      query.state.data && (query.state.data.running || query.state.data.queued)
        ? 4000
        : 30000,
  });
  if (!data) return null;
  if (!data.running && !data.queued && !data.failed) return null;
  const progress =
    data.progress_total > 0
      ? ` ${Math.round((100 * data.progress_done) / data.progress_total)}%`
      : "";
  return (
    <span className="jobs" title={data.message}>
      {data.running > 0 && `processing${progress} · `}
      {data.queued > 0 && `${data.queued} queued · `}
      {data.failed > 0 && `${data.failed} failed · `}
      {data.message}
    </span>
  );
}

export default function App() {
  return (
    <div className="layout">
      <header className="topbar">
        <span className="brand">Tesla Viewer 2</span>
        <nav>
          <NavLink to="/" end>
            Library
          </NavLink>
          <NavLink to="/plates">Plates</NavLink>
          <a href="/admin/" target="_blank" rel="noreferrer">
            Admin
          </a>
        </nav>
        <JobsIndicator />
      </header>
      <main>
        <Routes>
          <Route path="/" element={<LibraryPage />} />
          <Route path="/day/:date" element={<DayPage />} />
          <Route path="/set/:id" element={<VideoSetPage />} />
          <Route path="/plates" element={<PlatesPage />} />
          <Route path="/plate/:text" element={<PlateProfilePage />} />
          <Route path="*" element={<div className="center">Page not found.</div>} />
        </Routes>
      </main>
    </div>
  );
}
