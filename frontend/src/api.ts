export type Source = {
  id: number;
  label: string;
  path: string;
  available: boolean;
  last_scan_at: string | null;
  video_sets: number;
  files: number;
};

export type Library = {
  sources: Source[];
  totals: {
    video_sets: number;
    files: number;
    plates: number;
    detections: number;
    sightings: number;
  };
  first_day: string | null;
  last_day: string | null;
  months: string[];
};

export type CalendarDay = {
  date: string;
  video_sets: number;
  duration_sec: number;
  first_start: string | null;
  kinds: Record<string, number>;
};

export type VideoSetSummary = {
  id: number;
  kind: string;
  start: string;
  duration_sec: number;
  source_label: string;
  city: string;
  street: string;
  reason: string;
  cameras: string[];
  plate_count: number;
  plate_scan_state: string;
  vehicle_count: number;
  vehicle_scan_state: string;
  latitude: number | null;
  longitude: number | null;
};

export type VideoFileInfo = {
  id: number;
  camera: string;
  stamp: string;
  duration_sec: number;
  missing: boolean;
  damaged: boolean;
};

export type SightingInfo = {
  plate_text: string;
  jurisdiction_code: string;
  hit_count: number;
  first_elapsed_ms: number;
  last_elapsed_ms: number;
  crop_url: string | null;
  vehicle_url: string | null;
  quality_level: string | null;
};

export type VehicleYearRange = {
  years: string;
  count: number;
};

export type VehicleModelBucket = {
  model: string;
  count: number;
  year_ranges: VehicleYearRange[];
};

export type VehicleMakeBucket = {
  make: string;
  count: number;
  share_pct: number;
  models: VehicleModelBucket[];
};

export type VehicleSummary = {
  total_vehicles: number;
  identified_vehicles: number;
  unidentified_vehicles: number;
  distinct_makes: number;
  classifier_models: string[];
  by_make: VehicleMakeBucket[];
  by_body_type: { body_type: string; count: number }[];
  by_color: { color: string; count: number }[];
};

export type VehicleTrackInfo = {
  id: number;
  track_number: number;
  camera: string;
  detector_label: string;
  first_elapsed_ms: number;
  last_elapsed_ms: number;
  best_elapsed_ms: number;
  frame_count: number;
  crop_url: string | null;
  secondary_crop_url: string | null;
  identifiable: boolean;
  make: string;
  model: string;
  generation: string;
  year_min: number | null;
  year_max: number | null;
  year_range: string;
  trim: string;
  body_type: string;
  color: string;
  view_angle: string;
  confidence: number;
  visual_cues: string;
  classifier_model: string;
  plate_text: string | null;
  error: string;
};

export type VehicleScanQueued = {
  job_id: number;
  created: boolean;
  vehicle_scan_state: string;
};

export type VideoSetDetail = VideoSetSummary & {
  files: VideoFileInfo[];
  sightings: SightingInfo[];
  vehicle_summary: VehicleSummary;
  vehicles: VehicleTrackInfo[];
};

export type PlateListItem = {
  text: string;
  jurisdiction_code: string;
  jurisdiction_name: string;
  series_label: string;
  jurisdiction_confidence: number;
  review_status: string;
  sighting_count: number;
  detection_count: number;
  first_seen: string | null;
  last_seen: string | null;
  crop_url: string | null;
  vehicle_url: string | null;
};

export type PlatePage = {
  items: PlateListItem[];
  total: number;
  page: number;
  page_size: number;
};

export type PlateEvent = {
  video_set_id: number;
  kind: string;
  start: string;
  city: string;
  street: string;
  source_label: string;
  hit_count: number;
  first_elapsed_ms: number;
  crop_url: string | null;
};

export type Detection = {
  id: number;
  raw_text: string;
  ocr_confidence: number;
  detect_confidence: number;
  quality_level: string;
  quality_score: number;
  bbox: [number, number, number, number];
  crop_url: string | null;
  vehicle_url: string | null;
  frame_url: string | null;
  camera: string;
  elapsed_ms: number;
  wall_time: string;
  video_set_id: number;
};

export type PlateProfile = {
  text: string;
  review_status: string;
  jurisdiction_code: string;
  jurisdiction_name: string;
  series_label: string;
  series_kind: string;
  jurisdiction_confidence: number;
  alternatives: { code: string; name: string; seriesLabel?: string; confidence: number }[];
  first_seen: string | null;
  last_seen: string | null;
  detection_count: number;
  sighting_count: number;
  distinct_days: number;
  crop_url: string | null;
  vehicle_url: string | null;
  places: string[];
  events: PlateEvent[];
  detections: Detection[];
};

export type JobsSummary = {
  queued: number;
  running: number;
  failed: number;
  message: string;
  progress_done: number;
  progress_total: number;
};

async function _requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, { credentials: "same-origin", ...init });
  const rawText = await response.text();
  let parsed: unknown = null;
  if (rawText) {
    try {
      parsed = JSON.parse(rawText);
    } catch {
      parsed = null;
    }
  }
  if (!response.ok) {
    const errObj =
      parsed && typeof parsed === "object"
        ? (parsed as { detail?: string; error_code?: string })
        : null;
    const message =
      errObj?.detail ||
      `${response.status} ${response.statusText} for ${url}`;
    throw new Error(message);
  }
  if (parsed === null) {
    throw new Error(`Unexpected non-JSON response from ${url}`);
  }
  return parsed as T;
}

export async function fetchJson<T>(url: string): Promise<T> {
  return _requestJson<T>(url);
}

export async function postJson<T>(url: string, body?: unknown): Promise<T> {
  return _requestJson<T>(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

export function formatDuration(seconds: number): string {
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function formatClock(iso: string): string {
  return iso.slice(11, 16);
}

export function formatDate(iso: string | null): string {
  return iso ? iso.slice(0, 10) : "—";
}

export const KIND_LABELS: Record<string, string> = {
  saved: "Saved",
  sentry: "Sentry",
  recent: "Recent",
  other: "Other",
};
