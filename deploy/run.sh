#!/usr/bin/env bash
# run.sh — launch the SAM3 road-intrusion/hazard consume pipeline on an edge GPU
# device (e.g. NVIDIA Jetson AGX Thor), with auto-restart + GPU telemetry polling.
#
# Consume mode: NO recording. An external capturer fills <OUTPUT_ROOT>/<camera>/tmp/
# with YYYYMMDD_HHMMSS_mmm.mp4 clips; we infer over them and write outputs under the
# namespaced sub-dir <camera>/<NAMESPACE>/ so we never collide with a co-located
# capturer's own folders. Depth can use Depth-Anything-3 (--depth-backend da3) or
# HuggingFace Depth-Anything-V2 (--depth-backend hf).
#
# Config via env vars:
#   ROAD_DEPLOY   deploy root dir (venv + models + DA3)   (default: $HOME/road_deploy)
#   VENV          python venv to activate                 (default: $ROAD_DEPLOY/.venv)
#   OUTPUT_ROOT   per-camera root the capturer fills      (default: $ROAD_DEPLOY/outputs)
#   NAMESPACE     output sub-dir under each camera        (default: grounding_watch)
#   DA3_ROOT      Depth-Anything-3 repo (has src/)        (default: $ROAD_DEPLOY/Depth-Anything-3)
#   DA3_WEIGHTS   DA3 metric weights dir                  (default: $ROAD_DEPLOY/models/depth-anything_DA3METRIC-LARGE)
#   WORKERS       concurrent in-flight cameras (central GPU batcher) (default: 4)
#   GBS           gpu-batch-size (images per GPU forward, VRAM bound) (default: 4)
#   GPU_POLL_SEC  tegrastats poll interval seconds        (default: 60)
#   REFRESH       road-mask re-inference interval seconds  (default: 30)
#   GATE          frame-change gating 1=on / 0=off         (default: 1)
#   GATE_MAX_SKIP heartbeat sec (force re-ground if static)(default: 20)
# Extra pipeline flags pass through:  bash deploy/run.sh --clip-fps 0.5
#   (passthrough overrides the baked gate flags, e.g. --no-change-gating)
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
ROAD_DEPLOY="${ROAD_DEPLOY:-$HOME/road_deploy}"
VENV="${VENV:-$ROAD_DEPLOY/.venv}"
# Consume <camera>/tmp/ feeds and write outputs under <camera>/<NAMESPACE>/.
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROAD_DEPLOY/outputs}"
NAMESPACE="${NAMESPACE:-grounding_watch}"
DA3_ROOT="${DA3_ROOT:-$ROAD_DEPLOY/Depth-Anything-3}"
DA3_WEIGHTS="${DA3_WEIGHTS:-$ROAD_DEPLOY/models/depth-anything_DA3METRIC-LARGE}"
WORKERS="${WORKERS:-4}"
GBS="${GBS:-4}"
GPU_POLL_SEC="${GPU_POLL_SEC:-60}"

[ -x "$VENV/bin/python" ] || { echo "[run] ERROR: venv not found: $VENV — run deploy/setup.sh first"; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"
# $REPO for the vendored `sam3` package, $REPO/scripts for task2_road_hazard_lib.
export PYTHONPATH="$REPO:$REPO/scripts${PYTHONPATH:+:$PYTHONPATH}"
# Read SAM3 weights from the LOCAL HF cache only (pre-placed ~/.cache/huggingface,
# 3.3GB); no internet ping to the hub at startup. DA3 is already local (--da3-weights).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$REPO/logs"
STAMP="$(date '+%Y%m%d_%H%M%S')"
APP_LOG="$REPO/logs/run_${STAMP}.log"
GPU_LOG="$REPO/logs/run_${STAMP}_gpu.log"

# --- GPU polling: tegrastats (Thor; nvidia-smi util is unavailable), else skip ---
POLL_PID=""
if command -v tegrastats >/dev/null 2>&1; then
    tegrastats --interval "$((GPU_POLL_SEC * 1000))" > "$GPU_LOG" 2>&1 &
    POLL_PID=$!
else
    echo "[run] tegrastats not found — skipping GPU polling (dev box?)" | tee -a "$APP_LOG"
fi

USER_QUIT=0; CHILD_PID=""
on_signal() { USER_QUIT=1; [ -n "$CHILD_PID" ] && kill -INT "$CHILD_PID" 2>/dev/null || true; }
trap on_signal INT TERM
cleanup() { [ -n "$POLL_PID" ] && kill "$POLL_PID" 2>/dev/null || true; }
trap cleanup EXIT

# frame-change gating (real-time lever): default ON; GATE=0 disables. Baked BEFORE
# "$@" so a passthrough flag (e.g. --no-change-gating) still wins.
GATE_ARGS=()
if [ "${GATE:-1}" = "1" ]; then
  GATE_ARGS=( --change-gating --change-gate-max-skip-sec "${GATE_MAX_SKIP:-20}" )
fi

CMD=( python "$REPO/scripts/task2_road_hazard.py"
      --consume-clips
      --output "$OUTPUT_ROOT"
      --output-namespace "$NAMESPACE"
      --device cuda
      --offload-text-encoder
      --camera-workers "$WORKERS"
      --gpu-batch-size "$GBS"
      --gpu-batch-wait-ms 30
      --stats-interval-sec 10
      --sam3-weights "${SAM3_WEIGHTS:-$ROAD_DEPLOY/models/sam3/sam3.pt}"
      --depth-backend da3
      --da3-root "$DA3_ROOT"
      --da3-weights "$DA3_WEIGHTS"
      --road-refresh-interval-seconds "${REFRESH:-30}"
      ${GATE_ARGS[@]+"${GATE_ARGS[@]}"}
      "$@" )

echo "[run] venv=$VENV output=$OUTPUT_ROOT ns=$NAMESPACE workers=$WORKERS gbs=$GBS da3=$DA3_ROOT" | tee "$APP_LOG"
echo "[run] ${CMD[*]}" | tee -a "$APP_LOG"

# --- supervisor: auto-restart on crash, stop on clean exit / Ctrl-C / crash-loop ---
RESTARTS=0; FAST_FAILS=0
while true; do
    start_ts=$(date +%s)
    "${CMD[@]}" > >(tee -a "$APP_LOG") 2>&1 &
    CHILD_PID=$!
    wait "$CHILD_PID"; rc=$?
    CHILD_PID=""
    dur=$(( $(date +%s) - start_ts ))

    [ "$USER_QUIT" -eq 1 ] && { echo "[run] user exit (rc=$rc) — no restart" | tee -a "$APP_LOG"; break; }
    [ "$rc" -eq 0 ] && { echo "[run] clean exit — no restart" | tee -a "$APP_LOG"; break; }

    if [ "$dur" -lt 60 ]; then FAST_FAILS=$((FAST_FAILS + 1)); else FAST_FAILS=0; fi
    if [ "$FAST_FAILS" -ge 5 ]; then
        echo "[run] 5 fast failures (<60s) — crash loop, abort" | tee -a "$APP_LOG"; break
    fi
    RESTARTS=$((RESTARTS + 1))
    echo "[run] crash rc=$rc (${dur}s) — restart #$RESTARTS in 3s" | tee -a "$APP_LOG"
    sleep 3
done
