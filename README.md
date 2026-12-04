# SAM 3 Road Intrusion Detection

A real-time, open-vocabulary **road intrusion and roadway hazard detection pipeline** built on top of Meta's [SAM 3 (Segment Anything with Concepts)](https://github.com/facebookresearch/sam3), designed for fixed roadside CCTV streams and edge GPU deployment (e.g., NVIDIA Jetson AGX Thor).

> **Upstream attribution:** This repository builds upon [facebookresearch/sam3](https://github.com/facebookresearch/sam3). For the original SAM 3 model overview, SA-Co benchmarks, and upstream notebook guides, see [`README_SAM3.md`](README_SAM3.md).

---

## Overview

Applying 2D open-vocabulary segmentation directly to roadside CCTV footage leads to recurring failure modes in long-running field deployments: background objects (overhanging branches, hillside rock patterns, roadside foliage) falsely overlap the 2D road mask, road ROI masks drift or bloat under monotonic union updates, low-FPS night-time flicker fragments object identities, and continuous per-frame grounding saturates edge GPUs.

This project addresses these challenges through a modular clip-based detection pipeline ([`scripts/task2_road_hazard_lib/`](scripts/task2_road_hazard_lib/)) targeting four primary static roadway intrusion/hazard categories:

- **Rockfall / Debris** (`road_rock`)
- **Soil / Mud** (`road_soil_or_mud`)
- **Fallen Trees / Branches** (`road_fallen_tree`)
- **Pooled Water / Flooding** (`road_water`)
- *(Optional / extensible)* **Pedestrians on Road** (`road_person`, using a dedicated feet-on-road test in [`person.py`](scripts/task2_road_hazard_lib/person.py) that bypasses planar ground-depth filtering)

---

## Key Contributions

1. **Stabilized Road ROI Tracking ([`road.py`](scripts/task2_road_hazard_lib/road.py))**
   - Replaces unbounded union accumulation with a `replace`-mode road ROI updater guarded by a maximum frame-coverage gate (`DEFAULT_ROAD_MAX_MASK_FRAME_RATIO = 0.5`) and configurable periodic refresh (`--road-refresh-interval-seconds`), preventing road mask bloat over multi-hour runs while adapting to camera pan/tilt.
2. **Lazy 3D Depth Consistency Filter ([`depth.py`](scripts/task2_road_hazard_lib/depth.py))**
   - Verifies whether 2D road-overlapping hazard masks actually lie on the road plane by comparing depth along the contact line ($\text{perimeter} \cap \text{road}$) against an adjacent road band ($\tau = 0.15$ relative depth tolerance), paired with a `phantom_only` off-road body guard.
   - Invoked lazily only when verifiable candidates survive 2D ROI filtering. Supports both HuggingFace Depth-Anything-V2 (`--depth-backend hf`) and local Depth-Anything-3 metric weights (`--depth-backend da3`).
3. **Sparse-FPS Per-Object Hazard Tracking ([`tracking.py`](scripts/task2_road_hazard_lib/tracking.py))**
   - Motion-model-free `HazardTracker` tailored for fixed CCTV and low sampling cadences (0.2–1.0 FPS). Associates detections via category-wise greedy mask IoU with a centroid-distance fallback, tracks elapsed dwell time in seconds, and uses hierarchical track lifetimes (confirmed tracks persist up to 12 hours to bridge night-time detection flicker; unconfirmed single-frame noise retires in 300 seconds).
4. **Decoupled Clip Pipeline, Change Gating & Multi-Camera GPU Batching ([`clip_consumer.py`](scripts/task2_road_hazard_lib/clip_consumer.py), [`change_gate.py`](scripts/task2_road_hazard_lib/change_gate.py), [`gpu_batcher.py`](scripts/task2_road_hazard_lib/gpu_batcher.py))**
   - Decouples FFmpeg RTSP clip recording (`clip_recorder.py`) from GPU inference (`--consume-clips`) with cross-clip strided sampling (`clip_extract.py`) and background decode prefetching.
   - Optional road-ROI grayscale frame-change gating (`--change-gating`) skips SAM 3 + depth grounding on static scenes while advancing tracker dwell times, bounded by a periodic forced re-grounding heartbeat (`--change-gate-max-skip-sec 20`).
   - Multi-camera worker threads (`--camera-workers > 1`) feed a central `GpuBatcher` that coalesces same-prompt inference requests across cameras within VRAM limits (`--gpu-batch-size`).
5. **Event Still & Pre/Post Original Footage Archiving ([`event_clip.py`](scripts/task2_road_hazard_lib/event_clip.py))**
   - `EventRecorder` writes an immediate detection still and assembles a $\pm 10\text{ s}$ original-footage event clip at an independent output FPS (`--event-clip-fps`). Output directories can be isolated via `--output-namespace` when co-located with an external clip capturer.
6. **Optional Road-ROI Tiling Pass ([`tiling.py`](scripts/task2_road_hazard_lib/tiling.py))**
   - Opt-in `--tile-mode roi` crops and letterboxes the road ROI to SAM 3's native 1008×1008 resolution to improve recall on small, distant hazards.

---

## System Architecture

```mermaid
flowchart TD
    A[RTSP Stream / External Capturer] -->|clip_recorder.py<br/>FFmpeg 3s clips| B[(tmp/*.mp4)]
    B --> C[select_next_clip<br/>FIFO unclaimed clip]
    C --> D[decode_frames_strided<br/>Cross-clip frame stride + prefetch]
    D --> E{Change Gating?<br/>Road ROI static}
    E -->|Static, skip GPU| F[Reuse last grounded detections]
    E -->|Changed / Heartbeat| G[GPU: SAM 3 Encode & Grounding<br/>+ Central GpuBatcher]
    G --> H[finalize_frame<br/>CPU Filter Chain]
    F --> H
    H --> I[Render Overlay JPEG<br/>Hazard frames only]
    I --> J[EventRecorder<br/>Detection still + ±10s original clip]
    H --> K[JSONL / Event Log / timing.csv]
```

### Per-Frame Filter Chain (`finalize_frame`)

```text
Raw SAM 3 Hazard Masks (per category)
  ├─ 1. filter_by_road_roi         2D overlap ratio / absolute pixel floor / road-coverage guard
  ├─ 2. Depth Consistency Filter   Contact-line vs. neighbor road depth (τ = 0.15) + phantom_only body guard (lazy)
  ├─ 3. limit_hazard_detections    Per-category cap (--max-detections-per-category)
  ├─ 4. Optional YOLO Suppression  Drop hazard masks inside vehicle bounding boxes (--use-yolo)
  ├─ 5. TemporalConfirmation       Category-level window confirmation (--temporal-window / --temporal-min-hits)
  └─ 6. HazardTracker.update       Mask IoU + centroid association, persistent track_id & dwell_sec
```

<p align="center">
  <img src="docs/superpowers/specs/images/2026-05-28-depth-consistency/fig1_c_strategy_geometry.png" width="46%" alt="Depth consistency contact-line geometry" />
  <img src="docs/superpowers/specs/images/2026-05-28-depth-consistency/fig2_pipeline_lazy_invocation.png" width="46%" alt="Lazy depth invocation pipeline" />
</p>

For a complete module-by-module walkthrough, see [`scripts/task2_road_hazard_lib/PIPELINE.md`](scripts/task2_road_hazard_lib/PIPELINE.md).

---

## Repository Structure

```text
sam3-road-intrusion-detection/
├── README.md                              # Project documentation (this file)
├── README_SAM3.md                         # Original Meta SAM 3 README
├── LICENSE                                # Meta SAM License
├── pyproject.toml                         # Package metadata (numpy>=1.26, transformers>=4.40)
├── sam3/                                  # Upstream SAM 3 package (minor importlib.resources patch in model_builder.py)
├── scripts/
│   ├── task2_road_hazard.py               # CLI entry point
│   ├── task2_road_hazard_lib/             # Core detection pipeline (26 Python modules + PIPELINE.md)
│   ├── bench_*.py                         # Clip/phase throughput benchmark scripts
│   ├── spike_*.py                         # Grounding batch / megabatch profiling scripts
│   └── gpu_util_monitor.py                # Headless GPU utilization & memory sampler
├── test/                                  # Unit & integration test suite (31 pipeline tests + upstream io_utils)
├── deploy/                                # Edge / Jetson deployment helpers (setup.sh, run.sh, requirements.sam3.txt)
└── docs/superpowers/specs/                # Design specifications and architecture figures
```

---

## Installation

### Prerequisites

- Python 3.12+
- PyTorch 2.7+ with CUDA 12.6+ (tested with PyTorch 2.10.0 + CUDA 12.8)
- `ffmpeg` on `PATH` (required for live RTSP clip recording and event clip assembly)

### Local Setup

```bash
# 1. Create and activate Conda environment
conda create -n sam3 python=3.12 -y
conda activate sam3

# 2. Install PyTorch with CUDA support
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Clone and install package in editable mode
git clone https://github.com/qkrwogus98/sam3-road-intrusion-detection.git
cd sam3-road-intrusion-detection
pip install -e .

# 4. Install pipeline runtime extras (OpenCV, etc. if not already present)
pip install opencv-python
```

### Model Weights

- **Online (HuggingFace Hub):** Request access to [`facebook/sam3`](https://huggingface.co/facebook/sam3) and authenticate via `hf auth login`. Depth-Anything-V2 (`depth-anything/Depth-Anything-V2-Small-hf`) downloads automatically on first use.
- **Offline / Air-Gapped:** Pass `--sam3-weights /path/to/sam3.pt` to load SAM 3 directly from a local checkpoint without HuggingFace Hub access, and optionally use `--depth-backend da3 --da3-root <path> --da3-weights <path>` for local Depth-Anything-3 metric weights.

---

## Usage

Entry point: `scripts/task2_road_hazard.py` (requires `PYTHONPATH=scripts` or running directly as a script).

### 1. Single Image or Image Directory

```bash
# Single image
python scripts/task2_road_hazard.py \
  --image path/to/road_frame.jpg \
  --output out_demo

# Sorted directory of images
python scripts/task2_road_hazard.py \
  --image-dir path/to/frames/ \
  --output out_demo
```

### 2. Local Video File

```bash
python scripts/task2_road_hazard.py \
  --video path/to/road_clip.mp4 \
  --output out_video \
  --process-every-seconds 1.0 \
  --device cuda
```

### 3. Live RTSP Multi-Camera Stream (Record + Infer)

Create a local stream list file (e.g., `ip`, which is excluded by `.gitignore` — **never commit real credentials or camera URLs**), one RTSP URL per line:

```text
rtsp://user:password@camera-host-1.example:554/stream1
rtsp://user:password@camera-host-2.example:554/stream1
```

Run live clip recording and concurrent batched inference:

```bash
python scripts/task2_road_hazard.py \
  --ip-file ip \
  --output out_live \
  --device cuda \
  --offload-text-encoder \
  --camera-workers 4 \
  --gpu-batch-size 4 \
  --gpu-batch-wait-ms 30 \
  --stats-interval-sec 10 \
  --depth-backend hf \
  --clip-fps 1.0 \
  --road-refresh-interval-seconds 30 \
  --change-gating \
  --rtsp-transport tcp \
  --stream-open-timeout-ms 5000
```

### 4. Consume-Only Mode (Co-Located Capturer / Edge Deployment)

When an external process writes rolling clips into `<output>/<camera_id>/tmp/YYYYMMDD_HHMMSS_mmm.mp4`, run in consume-only mode with an isolated output namespace:

```bash
python scripts/task2_road_hazard.py \
  --consume-clips \
  --output /path/to/camera_outputs \
  --output-namespace grounding_watch \
  --device cuda \
  --offload-text-encoder \
  --camera-workers 12 \
  --gpu-batch-size 4 \
  --clip-fps 0.2 \
  --change-gating \
  --change-gate-max-skip-sec 20 \
  --road-refresh-interval-seconds 30 \
  --sam3-weights /path/to/models/sam3/sam3.pt \
  --depth-backend da3 \
  --da3-root /path/to/Depth-Anything-3 \
  --da3-weights /path/to/models/depth-anything_DA3METRIC-LARGE
```

### Per-Camera Output Layout (Clip / Consume Mode)

```text
<output>/<camera_id>/
├── tmp/                         # Input rolling clips (YYYYMMDD_HHMMSS_mmm.mp4, shared)
└── <output_namespace>/          # Isolated outputs (or directly under <camera_id>/ if empty)
    ├── processed/               # <stem>.done markers + overlay JPEGs for hazard frames
    ├── events/<event_ts>/       # Detection still (.jpg) + ±window original footage (.mp4)
    ├── depth/                   # Lazy depth map PNGs + completion markers
    ├── road_masks/              # Cached per-camera road ROI (.npz)
    └── log/                     # events.log, detections.jsonl, timing.csv
```

### Key CLI Options

| Flag | Default | Description |
|---|---|---|
| `--consume-clips` | `False` | Consume pre-recorded clips from `<output>/<cam>/tmp/` without recording |
| `--clip-seconds` | `3.0` | Length of recorded rolling clips in seconds (live mode) |
| `--clip-fps` | `1.0` | Cross-clip frame sampling & inference rate |
| `--change-gating` | `False` | Skip SAM 3 + depth grounding when the road ROI is unchanged |
| `--change-gate-max-skip-sec` | `20.0` | Heartbeat forcing periodic re-grounding on fully static scenes |
| `--camera-workers` | `1` | `1` = serial round-robin; `>1` = concurrent per-camera workers + central `GpuBatcher` |
| `--gpu-batch-size` | `4` | Max images coalesced per GPU forward in `GpuBatcher` |
| `--confidence` | `0.3` | SAM 3 detection confidence threshold |
| `--overlap` | `0.01` | Minimum 2D hazard-road overlap ratio |
| `--depth-backend` | `hf` | `hf` (Depth-Anything-V2) or `da3` (local Depth-Anything-3 metric) |
| `--depth-consistency-tol` | `0.15` | Relative depth tolerance $\tau$ between contact line and neighbor road |
| `--depth-body-check-mode` | `phantom_only` | Off-road body depth policy (`phantom_only`, `always`, `off`) |
| `--track-max-age-sec` | `43200.0` | Confirmed track retirement window in seconds (12h) |
| `--track-unconfirmed-max-age-sec` | `300.0` | Unconfirmed noise track retirement window in seconds |
| `--event-window-sec` | `10.0` | Original footage saved before and after each hazard event ($\pm 10\text{ s}$) |
| `--event-clip-fps` | `1.0` | Saved event clip frame rate (independent of `--clip-fps`) |
| `--tile-mode` | `off` | `roi` enables an extra letterboxed road-ROI pass for small hazards |
| `--offload-text-encoder` | `False` | Pre-encode fixed prompts and offload text encoder from GPU (~1.4 GB VRAM saved) |
| `--sam3-weights` | `None` | Local `sam3.pt` checkpoint path (bypasses HuggingFace Hub) |
| `--output-namespace` | `""` | Sub-directory isolating outputs from co-located services |

---

## Edge Deployment (Jetson AGX Thor)

Helper scripts in [`deploy/`](deploy/) support running the consume pipeline inside an existing edge Python virtual environment (online or offline with pre-populated wheels in `deploy/wheel/`):

```bash
# 1. Install additional pure-Python/mask dependencies into an existing venv
ROAD_DEPLOY=/path/to/deploy_root bash deploy/setup.sh

# 2. Launch consume pipeline with auto-restart supervisor and tegrastats GPU telemetry
ROAD_DEPLOY=/path/to/deploy_root WORKERS=12 GBS=4 GATE=1 REFRESH=30 bash deploy/run.sh
```

Main environment variables for [`deploy/run.sh`](deploy/run.sh): `ROAD_DEPLOY`, `VENV`, `OUTPUT_ROOT`, `NAMESPACE`, `WORKERS`, `GBS`, `GATE`, `GATE_MAX_SKIP`, `REFRESH`, `SAM3_WEIGHTS`, `DA3_ROOT`, `DA3_WEIGHTS`.

---

## Testing & Benchmarks

Run the full unit and integration test suite (178 tests across 32 files, no GPU required for mocked pipeline tests):

```bash
conda activate sam3
PYTHONPATH=scripts python -m unittest discover -s test -p "test_*.py"
```

Profiling and monitoring utilities in `scripts/`:

- [`scripts/bench_clip_phases.py`](scripts/bench_clip_phases.py) / [`scripts/bench_phase_breakdown.py`](scripts/bench_phase_breakdown.py): Per-stage latency breakdown (decode, SAM 3 encode/grounding, depth, render)
- [`scripts/bench_clip_throughput.py`](scripts/bench_clip_throughput.py) / [`scripts/bench_process_clip.py`](scripts/bench_process_clip.py): Clip throughput & batching micro-benchmarks
- [`scripts/gpu_util_monitor.py`](scripts/gpu_util_monitor.py): Headless GPU utilization and memory sampler for workstations and Jetson boards

---

## Design Documentation

| Document | Topic |
|---|---|
| [`scripts/task2_road_hazard_lib/PIPELINE.md`](scripts/task2_road_hazard_lib/PIPELINE.md) | End-to-end architecture, filter chain, concurrency model, and module map |
| [`docs/superpowers/specs/2026-05-28-depth-consistency-filter-design.md`](docs/superpowers/specs/2026-05-28-depth-consistency-filter-design.md) | 3D depth consistency filter geometry, lazy invocation, and diagrams |
| [`docs/superpowers/specs/2026-05-28-road-roi-tiling-design.md`](docs/superpowers/specs/2026-05-28-road-roi-tiling-design.md) | Road-ROI crop & letterbox tiling pass for small hazards |
| [`docs/superpowers/specs/2026-06-03-hazard-object-tracking.md`](docs/superpowers/specs/2026-06-03-hazard-object-tracking.md) | Sparse-FPS per-object tracking, hierarchical retirement, and dwell time |
| [`docs/superpowers/specs/2026-06-05-realtime-clip-hazard-pipeline-design.md`](docs/superpowers/specs/2026-06-05-realtime-clip-hazard-pipeline-design.md) | Decoupled clip recording & inference architecture |
| [`docs/superpowers/specs/2026-06-05-road-person-detection-design.md`](docs/superpowers/specs/2026-06-05-road-person-detection-design.md) | Optional feet-on-road pedestrian detection (`road_person`) |

---

## License & Citation

This repository is distributed under the **SAM License** inherited from upstream SAM 3 — see [`LICENSE`](LICENSE) for details. See [`README_SAM3.md`](README_SAM3.md) for the full upstream SAM 3 documentation.

If you use SAM 3 in your research, please cite the original Meta SAM 3 paper:

```bibtex
@misc{carion2025sam3segmentconcepts,
      title={SAM 3: Segment Anything with Concepts},
      author={Nicolas Carion and Laura Gustafson and Yuan-Ting Hu and Shoubhik Debnath and Ronghang Hu and Didac Suris and Chaitanya Ryali and Kalyan Vasudev Alwala and Haitham Khedr and Andrew Huang and Jie Lei and Tengyu Ma and Baishan Guo and Arpit Kalla and Markus Marks and Joseph Greer and Meng Wang and Peize Sun and Roman Rädle and Triantafyllos Afouras and Effrosyni Mavroudi and Katherine Xu and Tsung-Han Wu and Yu Zhou and Liliane Momeni and Rishi Hazra and Shuangrui Ding and Sagar Vaze and Francois Porcher and Feng Li and Siyuan Li and Aishwarya Kamath and Ho Kei Cheng and Piotr Dollár and Nikhila Ravi and Kate Saenko and Pengchuan Zhang and Christoph Feichtenhofer},
      year={2025},
      eprint={2511.16719},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.16719},
}
```
