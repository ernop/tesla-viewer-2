# Vehicle Make, Model, and Year Recognition (VMMR): Research & Model Survey

*Prepared for `tesla-viewer-2` on 2026-11-30.*

## 1. Why 2026 California Dashcam Video Breaks Academic Checkpoints

Evaluating public VMMR models against real 2026 Silicon Valley highway footage (**VideoSet #30**: `2026-01-14 09:33:34`, CA-85 N, Mountain View, 2m 42s, 2896x1876 HW4 front camera) exposes four structural gaps in traditional academic classifiers:

1. **Pre-2020 training cutoffs:** Most widely shared checkpoints were trained on Stanford Cars (cutoff **2012**), CompCars (cutoff **2015**), or VMMRdb (cutoff **2016**, with small 2019-2020 additions). On CA-85 in 2026, large shares of traffic consist of 2020-2026 crossovers and EVs (Tesla Model Y, Highland Model 3, Cybertruck, Hyundai Ioniq 6, Honda Prologue, Chevrolet Blazer EV, Polestar 2, Volkswagen ID.4, Mercedes-Benz EQB). Closed-set networks physically lack those output classes and silently misclassify them into unrelated 2000s-2010s models.
2. **Rear-facing highway bias:** Dashcam traffic moves away from the camera, so ~90% of identifiable vehicles show rear 3/4 or straight-rear views, often with glare, barrier occlusion, or adjacent-car overlap.
3. **Year vs. visual generation ambiguity:** A 2020 and a 2023 Tesla Model Y share virtually identical exterior sheetmetal. Any model forced to emit a single year guesses noisily; useful output predicts a **visual generation year range** (e.g., `2018-2023` pre-Highland Model 3 vs. `2024-2026` Highland Model 3).
4. **Video counting needs tracking, not per-frame classification:** A single car on a highway appears in 30-150 consecutive frames. Counting cars without multi-object tracking double-counts slow traffic; classifying every frame wastes >95% of GPU compute.

---

## 2. Six-Tier Availability Survey

### Tier 1: Open-Weight Closed-Set Classifiers (HuggingFace, GitHub, NGC, OpenVINO)

| Model / Project | Backbone & Classes | Cutoff Year | Verified Findings |
|---|---|---|---|
| `Jordo23/vehicle-classifier` | EfficientNet-B4 (`timm`), 8,949 `Make Model Year` classes (VMMRdb) | Mainly <=2016 (some 2017-2020) | Author-reported ~50% top-1 / ~75-80% top-5. **No Model Y, Cybertruck, Rivian, Ioniq 6, Polestar 2, or Prologue.** HF `vehicle_classifier.onnx` (927 KB) fails to load because external weights (`*.onnx.data`) were not uploaded; `.pth` (135 MB) works. |
| `wms2537/VehicleDINO` | Frozen DINOv2 ViT-B/14 + LoRA + RT-DETR decoder; 164 makes, 2,005 models (CompCars) | ~2015 | Multi-task ONNX (472 MB FP32 / 146 MB INT8): detection, type, make/model, Re-ID, OCR in one pass. Checked `vehicledino_makes.json` / `vehicledino_models.json`: **only Tesla model is `TESLA Roadster`**; zero Rivian; heavily China-market CompCars taxonomy. |
| `Tanuj124/what-car-is-this-expanded` | EfficientNet-B0 (`safetensors`), 346 classes across 42 makes (CompCars + RIOTU) | 2021 (most <=2020) | High held-out accuracy (92.17% top-1) within its 346 closed classes, **0 Tesla classes and 0 Rivian classes** verified in `evaluation/labels.json`. Non-commercial license. |
| `dima806/car_models_image_detection` | ViT-base-patch16-224, 323 `Make Model` classes | ~2020 | 84.1% reported accuracy. **Includes `Tesla Model 3/S/X/Y`**, lacks years/generations, Rivian, Lucid, Cybertruck, Ioniq 5/6, and Polestar. |
| `therealcyberlord/stanford-car-vit-patch16` & `zededa/resnet50-cars` & `Dmustache/autosnap-car-model` | ViT / ResNet50 / Keras on Stanford Cars (196 classes) | **2012** | Only 1 Tesla (`Tesla Model S Sedan 2012`). Useful only as academic baselines. |
| NVIDIA NGC `VehicleMakeNet` | ResNet-18 (DeepStream / TAO), **20 makes only** | ~2019 | No model, no year, **no Tesla/Rivian/Hyundai/Kia**. |
| Intel OpenVINO `vehicle-attributes-recognition-barrier-0042` | Lightweight CNN, 4 vehicle types + 7 colors | N/A | **No make, model, or year** at all. |
| GitHub ITS pipelines (`Nada-Baili/Vehicle-Recognition`, `Pells31/Vehicle-Make-and-Model-Recognition`) | YOLO + SORT + ResNet/EfficientNet on VMMRdb / CarConnection | <=2018 | Pipeline templates only; still constrained by underlying dataset label cutoff. |

### Tier 2: Public Datasets & Structured Vehicle Taxonomies

| Resource | Scale | Temporal / Regional Scope | Notes |
|---|---|---|---|
| **Stanford Cars** | 16,185 images, 196 classes | <=2012 (US) | Obsolete for modern street traffic. |
| **CompCars** | ~136k web + ~50k surveillance images, 163 makes, 1,716 models | <=2015 (China/global) | Missing modern US pickups, SUVs, and EVs. |
| **VMMRdb** | ~291k images, ~9,170 MMY classes | 1950-2016 (US Craigslist/web) | Severe class fragmentation across visually identical model years. |
| **BoxCars116k** | 116,286 tracklet images, 693 fine-grained classes | <=2017 (Brno surveillance) | European fleet bias, viewpoint-aware 3D boxes. |
| **DVM-CAR** | 1.45M images, ~899 models | ~2000-2020 (UK) | Clean multi-view studio/used-car photos; UK specs (Vauxhall, right-hand drive, missing newer US models). |
| **CarConnection** (GitHub CSV mirrors) | ~64k scraped dealer/review photos | ~2010-2021 (US) | Better US trim/year tags than VMMRdb, still stops around 2021. |
| `Unit293/car_models_3887` (HF) | ~193k images, ~3,800 variants, 44 metadata columns | Multi-year web | Good source if training a custom closed-set / retrieval index. |
| Structured catalogs (`VehiclesDB`, `gor3a/vehicle-makes-models`, NHTSA vPIC) | Text/SQL/API schemas | Current (2025-2026) | Authoritative make/model/generation/body-style lists for canonicalization and US VIN decoding. |

### Tier 3: Zero-Shot Embeddings + Retrieval (CLIP / SigLIP 2 / PE-Core / DINOv2 + RAG)

Recent VMMR literature shifts away from rigid softmax heads toward open-world retrieval:
- **"Zero-Shot Vehicle Model Recognition via Text-Based Retrieval-Augmented Generation"** (Chang & Chen, Oct 2025, arXiv/FRUCT): Uses a VLM to extract structured visual cues, retrieves matching text specs via RAG, and lets an LLM resolve make/model without retraining when new model years launch.
- **"Veri-Car: towards open-world vehicle information retrieval"** (Mar 2025, arXiv): Benchmarks open-world OOD detection and dynamic class discovery using embedding retrieval.
- **Practical takeaway for `tesla-viewer-2`:** Contrastive backbones (`SigLIP 2`, `PE-Core`, `DINOv2`) + a curated gallery of 2015-2026 US rear-3/4 reference photos (~2,500 generation exemplars) is the cleanest path if millisecond-per-car throughput is needed across thousands of hours of driving video — zero per-car LLM latency once indexed, and adding a 2027 car is just inserting 5 reference images into a vector index.

### Tier 4: Local Open-Weight Vision-Language Models (RTX 3090, 24 GB VRAM)

Local VLMs run natively via Ollama (`127.0.0.1:11434`) with JSON schema constraints (`format`), keeping dashcam footage 100% on-machine:
- **`qwen3-vl:30b-a3b-instruct-q4_K_M` (19 GB MoE, 3B active):** Fits inside 24 GB VRAM alongside the 1 GB desktop reserve. Instruct variant avoids wasted thinking tokens and delivered the best speed/accuracy ratio in our empirical benchmark (**2.18 s/car, 92.9% Make, 71.4% Make+Model**).
- **`gemma4:31b` (20 GB Q4_K_M, `think=false`):** Fits with Ollama's 3200 MiB fit margin (52/61 layers on GPU). Solid Make accuracy (71.4%) at **5.73 s/car**, though weaker than Qwen3-VL 30B-A3B on rear lightbars (confused Polestar 2 and Honda Prologue) unless `think=true` is enabled (14-87 s/car).
- **`qwen3-vl:8b` (6.2 GB):** Ollama's default `:8b` tag forces internal thinking tokens even with `think: false`, causing 9.25 s/car latency and empty responses when `num_predict` is bounded.
- **`qwen3.8:27b-q8_0` (29 GB):** Exceeds 24 GB VRAM, spilling onto system RAM and dropping to **56.31 s/car** with frequent badge hallucinations.
- *(Note on `InternVL3` / `Qwen2.5-VL`)*: Viable alternatives on HuggingFace/vLLM, though Qwen3-VL MoE (`30b-a3b-instruct`) gives superior throughput on a 24 GB card.

### Tier 5: Cloud Frontier VLMs (Design Reference Only — Not Used on Local Footage)

For reference when privacy permits sending cropped cars externally:
- **Cost arithmetic for 500 cropped cars** (512-768 px JPEG ~500-1,000 input tokens + ~120 output JSON tokens):
  - **Low-cost tier** (e.g., Gemini Flash / Claude Haiku / GPT-5/6 nano-mini): roughly **\$0.05 to \$0.35 per 500 cars**.
  - **Frontier reasoning tier** (e.g., Gemini Pro / Claude Sonnet / Claude Opus / GPT-6 Astra): roughly **\$1.50 to \$6.00 per 500 cars**.
- Commercial cloud VLMs have the widest up-to-date automotive knowledge (2025-2026 facelifts and niche EVs) but introduce API cost, rate limits, and third-party image retention policies.

### Tier 6: Commercial Specialized VMMR SDKs & Plate-to-VIN

| Vendor | Deployment | Coverage | Pricing Model |
|---|---|---|---|
| **CarNet.ai** | Cloud REST API or offline CarNet Server | ~3,910 generations (1995-present), monthly updates, claimed >97% on clean shots | Cloud from ~35 EUR/mo (1,000 req/day); on-prem custom quote |
| **Plate Recognizer** (Snapshot / Stream MMC) | On-prem Docker (`platerecognizer/alpr`) or Cloud | Plate + Make + Model + Color + orientation | Lookup-based monthly / per-camera subscription |
| **DTK / Sighthound VMMR SDK** | Local C++/C#/Python SDK (CUDA/TensorRT) | 2,000+ make/model/generation classes | Perpetual developer/server licensing |
| **Rekor / OpenALPR** (CarCheck / Scout) | Local agent or Cloud | Plate + Make/Model/Color + body | Scout from ~\$12-\$72/camera/mo; CarCheck usage-based |
| **Vaxtor** (VaxALPR + MMC) | Edge camera / Docker (`vaxtor/vaxtorlpr`) | Plate + MMC + pose | Perpetual per-channel + MMC module |

**US Plate-to-VIN note:** When a vehicle's license plate is readable (36 of 127 tracks in VideoSet #30), a paid US DMV/commercial plate-to-VIN API can resolve the **exact factory year, trim, and engine**, bypassing visual year ambiguity completely — though it costs per lookup and only covers vehicles with readable plates.

---

## 3. Empirical Head-to-Head Benchmark (15 Real Crops from VideoSet #30)

All 5 models were tested on the exact same 15 crops extracted from VideoSet #30 (`2026-01-14 09:33:34`, CA-85 N, 2896x1876 front camera): **14 identifiable vehicles** (Honda Civic, Subaru Ascent, Toyota Highlander, Honda Prologue x2, Tesla Model 3, Hyundai Ioniq 6, Chrysler Pacifica, Polestar 2, Honda CR-V, Toyota Corolla, Toyota Camry, VW Jetta, Honda Odyssey) plus **1 barrier-occluded negative control** (`t0034`).

For the VLMs, reordering the JSON schema so `visual_cues` comes **first** (forcing badge/taillight observation before predicting `make`/`model`) visibly improved accuracy: on a 5-crop `gemma4:31b` re-test, cues-first fixed 2 of 5 previously missed vehicles (`Subaru Ascent` and `Honda Odyssey`) while cutting latency from 5.73 s to 5.15 s/car.

| Model | Latency / Car | Make Accuracy (14) | Make+Model Accuracy (14) | Negative Control (`t0034`) | Notes |
|---|---|---|---|---|---|
| `Jordo23/vehicle-classifier` (`.pth`, VMMRdb) | **14.3 ms** | 35.7% (5/14) | 28.6% (4/14) | Failed (guessed Leaf) | 0.51 GB VRAM; HF `.onnx` broken; fails on all post-2019 EVs/SUVs |
| `qwen3.8:27b-q8_0` (Ollama, `think=false`) | 56.31 s | 42.9% (6/14) | 35.7% (5/14) | Passed (`Unknown`) | 29 GB spills to CPU on 24 GB 3090; hallucinated Porsche/Saab |
| `qwen3-vl:8b` (Ollama, cues-first) | 9.25 s | 64.3% (9/14) | 28.6% (4/14) | Passed (`Unknown`) | Default `:8b` tag forces internal thinking; 2 timeouts at 3,072 tok |
| `gemma4:31b` (Ollama, `think=false`) | 5.73 s | 71.4% (10/14) | 50.0% (7/14) | Passed (`Unknown`) | Strong on common US cars; `think=true` hits 14-87 s/car |
| **`qwen3-vl:30b-a3b-instruct-q4_K_M`** (cues-first) | **2.18 s** | **92.9% (13/14)** | **71.4% (10/14)** | Guessed Suburban (dropped by geometry filter) | **Winner:** 2.6x faster than Gemma 4; nailed Polestar 2, Ioniq 6, Pacifica, Jetta, Odyssey |

---

## 4. Video Counting & `tesla-viewer-2` Pipeline Architecture

Implemented in `vehicles/` (`tesla-viewer-2`):

1. **VFR-safe streaming (`vehicles/extract.py`):** Decodes HW4 variable-frame-rate front MP4 clips via `ffmpeg` rawvideo pipe at `4.0 fps`, skipping duplicate frames across ~1-second clip overlaps.
2. **Stage 1 Detection (`vehicles/detector.py`, `vehicles/detect_worker.py`):** Runs `onnx-community/yolo26m-ONNX` (81.9 MB FP32, COCO vehicle classes `{car, motorcycle, bus, truck}`, class-agnostic NMS `IoU=0.70`) inside an isolated subprocess under `vehicles/gpu.py` (`DETECTOR_GPU_GB = 1.5`, measured **0.523 GB VRAM peak**, ~8 ms/frame warm). Exiting the subprocess returns 100% of ONNX Runtime's CUDA memory before Ollama loads.
3. **ByteTrack-style Tracking & Filtering (`vehicles/tracker.py`):**
   - Two-stage association: high-confidence (`>=0.45`) IoU (`>=0.22`) + fast-foreground center-distance catch (for cars passing rapidly along frame edges), then low-confidence (`0.20-0.45`) IoU (`>=0.35`). Tolerates `car`/`truck` label flicker across frames.
   - Geometry sliver filter drops flat rooftop slivers clipped behind highway median barriers (`aspect > 2.0` and `height < 6%` of frame height) and requires either `hits >= 4` with `height >= 4%` or `height >= 6%` of frame height (reducing raw VideoSet #30 tracks from 267 to 127 real vehicles).
   - Retains the highest-scoring crop (area, confidence, border penalty, Laplacian sharpness) plus an optional secondary crop >=1.0 s or >=20% horizontal shift away, capped at 768 px longest edge.
4. **Plate Cross-Linking (`vehicles/tracker.py`):** Matches accepted `PlateDetection` bounding boxes within +/-500 ms and +/-5% padded vehicle box to link `VehicleTrack.plate`.
5. **Stage 2 Identification (`vehicles/classifiers.py`):** Holds the RTX 3090 alone via `vehicles/gpu.py` (`alone=True, via='ollama'`), yields between vehicles if a higher-priority job waits, runs `qwen3-vl:30b-a3b-instruct-q4_K_M` with the cues-first JSON schema, normalizes make/model aliases and year ranges, and unloads Ollama cleanly on exit.
6. **Future Multi-Camera Expansion:** Currently scans the `front` camera (2896x1876, matching `plates/`). Adding `back` and `left_pillar`/`right_pillar` with timestamp/spatial deduplication as vehicles pass beside the ego car is the natural next step.

---

## 5. End-to-End Test Results on VideoSet #30

- **Clip:** VideoSet #30 (`2026-01-14 09:33:34`, Mountain View, CA-85 N, SavedClips, 2m 42s, 3 front clips)
- **Command:** `.venv/bin/python manage.py scanvehicles --set 30 --sync`
- **Total wall time:** **4m 42.3s** (~18s Stage 1 for 623 frames + ~26s model load + ~238s classifying 127 tracks)
- **Counts:** **127 vehicles tracked** -> **124 identified** across **27 makes**, **3 unidentified**, **0 errors**, **36 linked to accepted plates**

### Make Breakdown (VideoSet #30)

| Make | Count | Share | Top Models & Year Ranges |
|---|---:|---:|---|
| Honda | 19 | 15.0% | CR-V (8: 2023-2026 x5, 2012-2016 x2, 2017-2022 x1), Civic (6), Accord (2), Odyssey (2), Fit (1) |
| Toyota | 18 | 14.2% | Camry (6), RAV4 (4), Corolla (2), Sienna (2), Harrier (1), Highlander (1), Prius (1), Tundra (1) |
| Tesla | 14 | 11.0% | Model 3 (8: 2024-2026 x4, 2018-2023 x4), Model Y (4), Cybertruck (1), Model S (1) |
| Ford | 12 | 9.4% | F-150 (6), E-Series (1), Escape (1), Explorer (1), F-650/F-750 (1), Fusion (1), Transit-250 (1) |
| Chevrolet | 6 | 4.7% | Silverado (2), Blazer EV (1), Express (1), Suburban (1), Tahoe (1) |
| Mazda | 6 | 4.7% | CX-5 (3), 3 (1), CX-50 (1), Mazda5 (1) |
| Subaru | 6 | 4.7% | Outback (3), Forester (2), Legacy (1) |
| BMW, Volkswagen | 5 each | 3.9% | X3/X5/X7/7 Series; Golf (2), Jetta (2), Tiguan (1) |
| Chrysler, International, Lexus, Mercedes-Benz, Porsche, Volvo | 3 each | 2.4% | Pacifica/Town & Country; 7600/7400; ES/RX/UX; EQB/EQS SUV/GLC; Cayenne/911; S80/XC60/XC70 |
| Audi, Infiniti, Nissan | 2 each | 1.6% | Q5/e-tron; Q50/QX60; Pathfinder/Rogue |
| Acura, Dodge, Hyundai, Jeep, Kenworth, Kia, Lincoln, Peterbilt, Polestar | 1 each | 0.8% | Integra, Charger, Ioniq 6, Grand Cherokee, T680, Optima, Nautilus, 389, Polestar 2 |

**Body types:** sedan (39), crossover (29), suv (23), pickup (14), minivan (8), van (4), hatchback (3), semi (2), wagon (2), coupe (1).

### Visual Spot-Check & Honest Error Notes

Inspecting 11 real persisted crops (`t0015`, `t0022`, `t0054`, `t0061`, `t0062`, `t0063`, `t0069`, `t0070`, `t0071`, `t0073`, `t0085`) confirmed:
- **High-accuracy wins:** Nailed the `2023-2026 Tesla Cybertruck` (`TREBYC`), `2023-2026 Chevrolet Blazer EV`, `2020-2023 Tesla Model Y` (`D1111`), `2019-2026 Porsche 911 (992)`, `2018-2023 Ford F-150` (`14441`), `2023-2026 Honda CR-V`, and correctly rejected the orange roadside utility trailer (`t0015`) as `Unknown`.
- **Known failure modes observed:**
  1. **Regional rebadging:** `t0071` is a US-market Toyota Venza, which the model labeled as its identical Japanese twin `Toyota Harrier` (add a USDM market prompt hint or alias map later).
  2. **2024+ Honda Prologue -> CR-V:** On `t0005` and `t0009` (`SBG1401`), the VLM read the `HONDA` tailgate wordmark correctly, then defaulted to the much more common `Honda CR-V` instead of `Honda Prologue`.
  3. **Barrier-gap re-entry splits:** A white International dump truck visible past a barrier gap (`t0062` and `t0063`) split into two tracks when occlusion lasted longer than `MAX_LOST_FRAMES = 6` (1.5 s).
  4. **Free-text color field:** Without a schema enum on `color`, the VLM occasionally produced compound strings (`"light green or silver"`, `"light blue/white"`); locking `color` to a normalized enum is an easy future cleanup.
