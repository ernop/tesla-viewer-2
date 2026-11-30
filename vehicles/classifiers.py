"""Vehicle make/model/year classifiers and canonical attribute normalization."""

from __future__ import annotations

import base64
import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from django.conf import settings

from vehicles import gpu

LOGGER = logging.getLogger("tv2.vehicles.classifiers")

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_VLM_MODEL = "qwen3-vl:30b-a3b-instruct-q4_K_M"
OLLAMA_LEAST_GB = 12.0
OLLAMA_TIMEOUT_SEC = 180
OLLAMA_UNLOAD_SEC = 60
MIN_VEHICLE_YEAR = 1950
MAX_VEHICLE_YEAR = 2027

BODY_TYPES = (
    "sedan",
    "suv",
    "crossover",
    "pickup",
    "hatchback",
    "minivan",
    "coupe",
    "van",
    "wagon",
    "convertible",
    "semi",
    "bus",
    "motorcycle",
    "other",
    "unknown",
)

VIEW_ANGLES = (
    "front",
    "rear",
    "front_3q",
    "rear_3q",
    "side",
    "top",
    "unknown",
)

# Cues-first schema forces the VLM to record visible badges/lights/proportions
# before committing to make/model/year.
VEHICLE_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "visual_cues",
        "identifiable",
        "view_angle",
        "body_type",
        "color",
        "make",
        "model",
        "generation",
        "year_min",
        "year_max",
        "trim",
        "confidence",
    ],
    "properties": {
        "visual_cues": {"type": "string"},
        "identifiable": {"type": "boolean"},
        "view_angle": {"type": "string", "enum": list(VIEW_ANGLES)},
        "body_type": {"type": "string", "enum": list(BODY_TYPES)},
        "color": {"type": "string"},
        "make": {"type": "string"},
        "model": {"type": "string"},
        "generation": {"type": "string"},
        "year_min": {"type": ["integer", "null"]},
        "year_max": {"type": ["integer", "null"]},
        "trim": {"type": "string"},
        "confidence": {"type": "number"},
    },
}

VLM_INSTRUCTIONS = (
    "You are an automotive identification expert analyzing dashcam crops of vehicles "
    "in California traffic (footage recorded in 2026).\n"
    "Identify the primary centered vehicle in the crop(s) and ignore adjacent background cars.\n"
    "If two crops are provided, both show the SAME vehicle at different moments or angles; "
    "combine cues from both.\n"
    "First describe visible cues briefly (under 35 words) in visual_cues: exact badge or lettering "
    "if legible, taillight/headlight shape, lightbars, grille, bumper trim, roofline, C-pillar, "
    "and proportions.\n"
    "Then identify make, model, generation, and the realistic visually-indistinguishable model-year "
    "range [year_min, year_max] for that exact body generation or facelift (for example, 2018-2023 "
    "for pre-Highland Tesla Model 3, 2024-2026 for Highland Model 3). Never invent a single narrow "
    "year when multiple model years look identical.\n"
    "If the vehicle is heavily occluded behind a median barrier, severely motion-blurred, or too "
    "distant/ambiguous to tell the make/model reliably, set identifiable=false, make=\"Unknown\", "
    "model=\"\", year_min=null, year_max=null, and confidence <= 0.3."
)

MAKE_ALIASES: dict[str, str] = {
    "acura": "Acura",
    "alfa romeo": "Alfa Romeo",
    "aston martin": "Aston Martin",
    "audi": "Audi",
    "bentley": "Bentley",
    "bmw": "BMW",
    "buick": "Buick",
    "byd": "BYD",
    "cadillac": "Cadillac",
    "chevrolet": "Chevrolet",
    "chevy": "Chevrolet",
    "chrysler": "Chrysler",
    "dodge": "Dodge",
    "fiat": "Fiat",
    "fisker": "Fisker",
    "ford": "Ford",
    "freightliner": "Freightliner",
    "genesis": "Genesis",
    "gmc": "GMC",
    "honda": "Honda",
    "hyundai": "Hyundai",
    "infiniti": "Infiniti",
    "isuzu": "Isuzu",
    "jaguar": "Jaguar",
    "jeep": "Jeep",
    "kenworth": "Kenworth",
    "kia": "Kia",
    "lamborghini": "Lamborghini",
    "land rover": "Land Rover",
    "landrover": "Land Rover",
    "lexus": "Lexus",
    "lincoln": "Lincoln",
    "lucid": "Lucid",
    "maserati": "Maserati",
    "mazda": "Mazda",
    "mb": "Mercedes-Benz",
    "mercedes": "Mercedes-Benz",
    "mercedes benz": "Mercedes-Benz",
    "mercedes-benz": "Mercedes-Benz",
    "mini": "MINI",
    "mitsubishi": "Mitsubishi",
    "nissan": "Nissan",
    "peterbilt": "Peterbilt",
    "polestar": "Polestar",
    "porsche": "Porsche",
    "ram": "Ram",
    "rivian": "Rivian",
    "rolls-royce": "Rolls-Royce",
    "saab": "Saab",
    "scion": "Scion",
    "subaru": "Subaru",
    "suzuki": "Suzuki",
    "tesla": "Tesla",
    "toyota": "Toyota",
    "vinfast": "VinFast",
    "volkswagen": "Volkswagen",
    "volvo": "Volvo",
    "vw": "Volkswagen",
    "unknown": "Unknown",
}

MODEL_ALIASES: dict[str, str] = {
    "bz4x": "bZ4X",
    "c-hr": "C-HR",
    "crv": "CR-V",
    "cr-v": "CR-V",
    "cx5": "CX-5",
    "cx-5": "CX-5",
    "cx30": "CX-30",
    "cx-30": "CX-30",
    "cx50": "CX-50",
    "cx-50": "CX-50",
    "cx9": "CX-9",
    "cx-9": "CX-9",
    "cx90": "CX-90",
    "cx-90": "CX-90",
    "eqb": "EQB",
    "eqe": "EQE",
    "eqs": "EQS",
    "ev6": "EV6",
    "ev9": "EV9",
    "f150": "F-150",
    "f-150": "F-150",
    "f250": "F-250",
    "f-250": "F-250",
    "f350": "F-350",
    "f-350": "F-350",
    "glb": "GLB",
    "glc": "GLC",
    "gle": "GLE",
    "gls": "GLS",
    "hrv": "HR-V",
    "hr-v": "HR-V",
    "id4": "ID.4",
    "id.4": "ID.4",
    "ioniq 5": "Ioniq 5",
    "ioniq 6": "Ioniq 6",
    "model 3": "Model 3",
    "model s": "Model S",
    "model x": "Model X",
    "model y": "Model Y",
    "mx-5": "MX-5",
    "r1s": "R1S",
    "r1t": "R1T",
    "rav 4": "RAV4",
    "rav4": "RAV4",
    "rx": "RX",
    "xc40": "XC40",
    "xc60": "XC60",
    "xc90": "XC90",
}


def load_vehicle_settings() -> dict:
    """Load optional gitignored data/vehicle_settings.json; fail loudly if malformed."""
    path = Path(settings.DATA_DIR) / "vehicle_settings.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def default_vlm_model() -> str:
    cfg = load_vehicle_settings()
    return str(cfg.get("vlm_model") or DEFAULT_VLM_MODEL).strip()


def default_ollama_url() -> str:
    cfg = load_vehicle_settings()
    return str(cfg.get("ollama_url") or DEFAULT_OLLAMA_URL).rstrip("/")


def normalize_make(raw_make: str) -> str:
    cleaned = " ".join((raw_make or "").strip().split())
    if not cleaned:
        return "Unknown"
    low = cleaned.lower()
    if low in MAKE_ALIASES:
        return MAKE_ALIASES[low]
    return cleaned


def normalize_model(raw_model: str, make: str) -> str:
    cleaned = " ".join((raw_model or "").strip().split())
    if not cleaned or cleaned.lower() in {"unknown", "none", "n/a"}:
        return ""
    if make and make.lower() != "unknown":
        prefix = make.lower() + " "
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    low = cleaned.lower()
    if low in MODEL_ALIASES:
        return MODEL_ALIASES[low]
    return cleaned


def _normalize_year(val) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        year = int(val)
    except (TypeError, ValueError):
        return None
    if MIN_VEHICLE_YEAR <= year <= MAX_VEHICLE_YEAR:
        return year
    return None


def normalize_vehicle_attrs(raw: dict) -> dict:
    """Validate and canonicalize parsed classifier output."""
    if not isinstance(raw, dict):
        raise ValueError("Vehicle classifier output must be a JSON object.")
    identifiable = raw.get("identifiable")
    if not isinstance(identifiable, bool):
        raise ValueError(f"identifiable must be boolean, got {identifiable!r}")
    conf_raw = raw.get("confidence")
    if isinstance(conf_raw, bool) or not isinstance(conf_raw, (int, float)):
        raise ValueError(f"confidence must be a number, got {conf_raw!r}")
    confidence = max(0.0, min(1.0, float(conf_raw)))

    visual_cues = str(raw.get("visual_cues") or "").strip()[:800]
    body_type = str(raw.get("body_type") or "unknown").strip().lower()
    if body_type not in BODY_TYPES:
        raise ValueError(f"Unexpected body_type {body_type!r}")
    view_angle = str(raw.get("view_angle") or "unknown").strip().lower()
    if view_angle not in VIEW_ANGLES:
        raise ValueError(f"Unexpected view_angle {view_angle!r}")

    color = " ".join(str(raw.get("color") or "").strip().lower().split())[:40]
    make = normalize_make(str(raw.get("make") or ""))
    model = normalize_model(str(raw.get("model") or ""), make)
    generation = " ".join(str(raw.get("generation") or "").strip().split())[:120]
    trim = " ".join(str(raw.get("trim") or "").strip().split())[:80]

    year_min = _normalize_year(raw.get("year_min"))
    year_max = _normalize_year(raw.get("year_max"))
    if year_min is not None and year_max is not None and year_min > year_max:
        year_min, year_max = year_max, year_min

    if not identifiable or make in {"", "Unknown"}:
        identifiable = False
        make = "Unknown"
        model = ""
        generation = ""
        trim = ""
        year_min = None
        year_max = None

    return {
        "identifiable": identifiable,
        "make": make,
        "model": model,
        "generation": generation,
        "year_min": year_min,
        "year_max": year_max,
        "trim": trim,
        "body_type": body_type,
        "color": color,
        "view_angle": view_angle,
        "confidence": round(confidence, 3),
        "visual_cues": visual_cues,
    }


def parse_vlm_response(content: str) -> dict:
    """Strictly parse and normalize JSON from a VLM response."""
    if not content or not content.strip():
        raise ValueError("Model returned an empty response.")
    try:
        parsed = json.loads(content)
    except ValueError as exc:
        raise ValueError(f"Model response was not valid JSON: {exc}") from exc
    return normalize_vehicle_attrs(parsed)


@dataclass
class ClassificationResult:
    attrs: dict
    raw_response: dict
    elapsed_sec: float


class OllamaVLMClassifier:
    """Runs structured vehicle identification against a local Ollama vision model under the GPU gate."""

    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        lane: str = "backfill",
        who: str = "Tesla Viewer 2: vehicle classifier",
    ) -> None:
        self.model = model or default_vlm_model()
        self.base_url = (base_url or default_ollama_url()).rstrip("/")
        self.lane = lane
        self.who = who
        self.hold_what = f"{self.model} in Ollama"
        self._supports_thinking: bool | None = None

    def _post_json(self, path: str, payload: dict, timeout: int) -> dict:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", "replace")[:400]
            raise RuntimeError(
                f"Ollama {path} HTTP {exc.code} for {self.model}: {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}: {exc.reason}"
            ) from exc

    def _get_json(self, path: str, timeout: int = 10) -> dict:
        try:
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}: {exc.reason}"
            ) from exc

    def _check_thinking_support(self) -> bool:
        if self._supports_thinking is not None:
            return self._supports_thinking
        info = self._post_json("/api/show", {"model": self.model}, timeout=15)
        caps = info.get("capabilities") or []
        if "vision" not in caps:
            raise RuntimeError(
                f"Ollama model {self.model!r} does not advertise 'vision' capability (capabilities={caps})"
            )
        self._supports_thinking = "thinking" in caps
        return self._supports_thinking

    def hold(self) -> None:
        gpu.configure(self.who, self.lane, minutes=15, wait=gpu.QUEUE_WAIT_SECONDS)
        gpu.hold(self.hold_what, OLLAMA_LEAST_GB, alone=True, via="ollama")

    def unload(self) -> None:
        try:
            self._post_json(
                "/api/generate",
                {"model": self.model, "keep_alive": 0},
                timeout=30,
            )
            deadline = time.monotonic() + OLLAMA_UNLOAD_SEC
            while time.monotonic() < deadline:
                loaded = self._get_json("/api/ps", timeout=5).get("models", [])
                if not any(
                    m.get("name") == self.model or m.get("model") == self.model
                    for m in loaded
                ):
                    break
                time.sleep(0.5)
        finally:
            gpu.let_go(self.hold_what)

    def yield_if_needed(self) -> bool:
        if gpu.holding(self.hold_what) and gpu.should_yield():
            LOGGER.info("Yielding GPU hold %s for higher-priority work.", self.hold_what)
            self.unload()
            self.hold()
            return True
        return False

    def __enter__(self) -> "OllamaVLMClassifier":
        self._check_thinking_support()
        self.hold()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.unload()

    def classify_images(self, image_paths: list[Path]) -> ClassificationResult:
        if not image_paths:
            raise ValueError("classify_images requires at least one image path.")
        encoded = [
            base64.b64encode(Path(path).read_bytes()).decode("ascii")
            for path in image_paths
        ]
        if self._supports_thinking is None:
            self._check_thinking_support()

        payload: dict = {
            "model": self.model,
            "stream": False,
            "format": VEHICLE_JSON_SCHEMA,
            "keep_alive": "10m",
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [
                {"role": "system", "content": VLM_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": "Observe visible cues briefly, then identify the primary vehicle.",
                    "images": encoded,
                },
            ],
        }
        if self._supports_thinking:
            payload["think"] = False

        t0 = time.monotonic()
        body = self._post_json("/api/chat", payload, timeout=OLLAMA_TIMEOUT_SEC)
        elapsed = time.monotonic() - t0
        if body.get("error"):
            raise RuntimeError(f"Ollama error: {body['error']}")
        content = (body.get("message") or {}).get("content") or ""
        attrs = parse_vlm_response(content)
        raw_parsed = json.loads(content)
        return ClassificationResult(
            attrs=attrs,
            raw_response=raw_parsed,
            elapsed_sec=round(elapsed, 3),
        )
