#!/usr/bin/env bash
# setup.sh — install additional dependencies for the SAM3 road-intrusion consume
# pipeline into an existing edge/Jetson Python venv (online via PyPI, or offline
# if `deploy/wheel/*.whl` is pre-populated).
#
# Usage (from this repo root):
#   bash deploy/setup.sh
#   ROAD_DEPLOY=/path/to/deploy_root    bash deploy/setup.sh   # joint deploy dir
#   SAM3_CKPT=/path/to/sam3.pt          bash deploy/setup.sh   # verify pre-placed SAM3 weights
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
ROAD_DEPLOY="${ROAD_DEPLOY:-$HOME/road_deploy}"
VENV="${VENV:-$ROAD_DEPLOY/.venv}"
WHEEL_DIR="$HERE/wheel"
REQ="$HERE/requirements.sam3.txt"

arch="$(uname -m)"
echo "[setup] host arch=$arch"

VPY="$VENV/bin/python"
VPIP="$VENV/bin/pip"
[ -x "$VPY" ] || { echo "[setup] ERROR: venv not found: $VENV"; echo "        Create the base venv first, or set ROAD_DEPLOY/VENV."; exit 1; }
echo "[setup] reusing venv: $VENV ($("$VPY" --version 2>&1))"

# --- install extra deps (offline if deploy/wheel/*.whl is populated, else PyPI) ---
if compgen -G "$WHEEL_DIR/*.whl" >/dev/null; then
    echo "[setup] installing extra deps from $WHEEL_DIR (offline, --no-deps)"
    "$VPIP" install --no-input --no-index --find-links "$WHEEL_DIR" --no-deps -r "$REQ"
else
    echo "[setup] installing extra deps from PyPI ($REQ)"
    "$VPIP" install --no-input -r "$REQ"
fi

# --- pre-placed asset checks (offline Thor: we never download) ---
if [ -n "${SAM3_CKPT:-}" ]; then
    [ -f "$SAM3_CKPT" ] && echo "[setup] SAM3 ckpt OK: $SAM3_CKPT" \
        || { echo "[setup] ERROR: SAM3_CKPT not found: $SAM3_CKPT"; exit 1; }
else
    HF_HOME_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
    if compgen -G "$HF_HOME_DIR/hub/models--facebook--sam3*" >/dev/null; then
        echo "[setup] SAM3 weights found in HF cache ($HF_HOME_DIR)"
    else
        echo "[setup] WARN: SAM3 weights not in HF cache and SAM3_CKPT unset."
        echo "        Pre-place facebook/sam3 (~3.58GB) before run.sh on an offline Thor."
    fi
fi
DA3_ROOT="${DA3_ROOT:-$ROAD_DEPLOY/Depth-Anything-3}"
DA3_WEIGHTS="${DA3_WEIGHTS:-$ROAD_DEPLOY/models/depth-anything_DA3METRIC-LARGE}"
[ -d "$DA3_ROOT/src" ] && echo "[setup] DA3 src OK: $DA3_ROOT/src" \
    || echo "[setup] WARN: DA3 src missing: $DA3_ROOT/src (needed for --depth-backend da3)"
[ -f "$DA3_WEIGHTS/model.safetensors" ] && echo "[setup] DA3 weights OK" \
    || echo "[setup] WARN: DA3 weights missing: $DA3_WEIGHTS/model.safetensors"

# --- validate ---
echo "[setup] validating imports + GPU..."
PYTHONPATH="$REPO:$REPO/scripts" "$VPY" - <<'PY'
import torch, timm, numpy
assert torch.cuda.is_available(), "CUDA unavailable — check the venv / driver"
print("torch", torch.__version__, "| cuda", torch.version.cuda,
      "| device", torch.cuda.get_device_name(0),
      "| sm_", torch.cuda.get_device_capability(0))
print("numpy", numpy.__version__, "| timm", timm.__version__)
import task2_road_hazard_lib.runtime as rt          # noqa: F401
import task2_road_hazard_lib.depth as dp            # noqa: F401
# frame-change gating (--change-gating): no new deps (cv2+numpy already present),
# but verify the module imports so a half-synced deploy fails here, not at runtime.
import task2_road_hazard_lib.change_gate as cg      # noqa: F401
print("pipeline imports OK (incl. change_gate)")
PY
echo "[setup] done. Launch with: bash deploy/run.sh   (frame-change gating ON by default; GATE=0 to disable)"
