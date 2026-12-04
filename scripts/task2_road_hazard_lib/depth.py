"""Depth consistency filter for SAM3 road hazard pipeline.

See: docs/superpowers/specs/2026-05-28-depth-consistency-filter-design.md
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from .constants import (
    DEPTH_BODY_CHECK_MODE,
    DEPTH_BODY_REJECT_MAX_ROAD_OVERLAP_RATIO,
    DEPTH_BODY_REJECT_MIN_OFFROAD_RATIO,
    DEPTH_CONSISTENCY_TOL,
    DEPTH_MIN_SAMPLES,
    DEPTH_MODEL_ID,
    DEPTH_NEIGHBOR_RADIUS,
)
from .geometry import boundary_pixels, dilate_mask
from .runtime import cv2


def _depth_check_passthrough() -> Dict[str, Any]:
    return {
        "depth_contact_median": None,
        "depth_neighbor_median": None,
        "depth_off_body_median": None,
        "depth_rel_diff_contact": None,
        "depth_rel_diff_body": None,
        "depth_contact_samples": 0,
        "depth_neighbor_samples": 0,
        "depth_off_body_samples": 0,
        "depth_body_check_mode": None,
        "depth_body_road_overlap_ratio": None,
        "depth_body_offroad_ratio": None,
        "depth_body_reject_enabled": True,
        "depth_accepted": True,
        "depth_rejected_by": None,
    }


def _should_apply_body_depth_reject(
    det: Dict[str, Any],
    hazard_mask: np.ndarray,
    road_mask: np.ndarray,
    mode: str = DEPTH_BODY_CHECK_MODE,
    max_road_overlap_ratio: float = DEPTH_BODY_REJECT_MAX_ROAD_OVERLAP_RATIO,
    min_offroad_ratio: float = DEPTH_BODY_REJECT_MIN_OFFROAD_RATIO,
) -> tuple[bool, float, float]:
    """Return whether off-road body depth should be allowed to reject this mask."""
    mode = str(mode or DEPTH_BODY_CHECK_MODE).lower()
    road_overlap_ratio = float(det.get("road_overlap_ratio", 0.0) or 0.0)
    mask_area = max(int(hazard_mask.sum()), 1)
    offroad_ratio = float((hazard_mask & ~road_mask).sum()) / float(mask_area)

    if mode == "always":
        return True, road_overlap_ratio, offroad_ratio
    if mode == "off":
        return False, road_overlap_ratio, offroad_ratio
    if mode != "phantom_only":
        raise ValueError(
            "depth body check mode must be one of: always, phantom_only, off"
        )

    weak_road_support = road_overlap_ratio < max_road_overlap_ratio
    mostly_offroad = offroad_ratio >= min_offroad_ratio
    return weak_road_support and mostly_offroad, road_overlap_ratio, offroad_ratio


def _check_single_detection(
    det: Dict[str, Any],
    road_mask: np.ndarray,
    depth_map: np.ndarray,
    tau: float,
    neighbor_radius: int,
    min_samples: int,
    body_check_mode: str,
    body_reject_max_road_overlap_ratio: float,
    body_reject_min_offroad_ratio: float,
) -> Optional[Dict[str, Any]]:
    """Return a copy of `det` with `depth_check` attached if it passes, else None.

    Two parallel checks (spec D12):
      - contact line (boundary ∩ road) vs neighbor road
      - off-road body (hazard ∩ ¬road) vs neighbor road
    Low-road-overlap masks are rejected when either check fails. Both lacking
    samples → fallback ACCEPT.
    """
    hazard_mask = det["mask"].astype(bool)

    # (a) contact line = boundary(hazard) ∩ road
    perimeter = boundary_pixels(hazard_mask)
    contact = perimeter & road_mask

    # (b) neighbor road band = dilate(contact, R) ∩ road \ hazard
    band = dilate_mask(contact, neighbor_radius) & road_mask & ~hazard_mask

    # (b-2) D12: off-road body = hazard ∩ ¬road
    off_road_body = hazard_mask & ~road_mask

    contact_samples = int(contact.sum())
    band_samples = int(band.sum())
    off_body_samples = int(off_road_body.sum())
    body_reject_enabled, road_overlap_ratio, offroad_ratio = (
        _should_apply_body_depth_reject(
            det,
            hazard_mask,
            road_mask,
            mode=body_check_mode,
            max_road_overlap_ratio=body_reject_max_road_overlap_ratio,
            min_offroad_ratio=body_reject_min_offroad_ratio,
        )
    )

    meta = _depth_check_passthrough()
    meta["depth_contact_samples"] = contact_samples
    meta["depth_neighbor_samples"] = band_samples
    meta["depth_off_body_samples"] = off_body_samples
    meta["depth_body_check_mode"] = body_check_mode
    meta["depth_body_road_overlap_ratio"] = road_overlap_ratio
    meta["depth_body_offroad_ratio"] = offroad_ratio
    meta["depth_body_reject_enabled"] = body_reject_enabled

    # Need a usable comparison reference (the neighbor band). If even that is
    # too small, we can't verify anything → fallback ACCEPT.
    if band_samples < min_samples:
        return {**det, "depth_check": meta}

    d_neighbor = float(np.median(depth_map[band]))
    meta["depth_neighbor_median"] = d_neighbor

    # (c)+(d) contact-line check — only when sample count is sufficient.
    contact_ok = True
    if contact_samples >= min_samples:
        d_contact = float(np.median(depth_map[contact]))
        rel_diff_contact = abs(d_contact - d_neighbor) / (abs(d_neighbor) + 1e-6)
        meta["depth_contact_median"] = d_contact
        meta["depth_rel_diff_contact"] = float(rel_diff_contact)
        contact_ok = rel_diff_contact <= tau

    # (f) D12 — off-road body check — only when sample count is sufficient.
    body_ok = True
    if off_body_samples >= min_samples:
        d_off_body = float(np.median(depth_map[off_road_body]))
        rel_diff_body = abs(d_off_body - d_neighbor) / (abs(d_neighbor) + 1e-6)
        meta["depth_off_body_median"] = d_off_body
        meta["depth_rel_diff_body"] = float(rel_diff_body)
        if body_reject_enabled:
            body_ok = rel_diff_body <= tau

    # (e) Both branches lacking samples → can't verify → fallback ACCEPT.
    if contact_samples < min_samples and off_body_samples < min_samples:
        return {**det, "depth_check": meta}

    accepted = contact_ok and body_ok
    if not accepted:
        meta["depth_accepted"] = False
        meta["depth_rejected_by"] = (
            "off_road_body" if not body_ok else "contact_line"
        )
        return None

    meta["depth_accepted"] = True
    return {**det, "depth_check": meta}


def has_verifiable_detection(
    hazard_results: Dict[str, List[Dict[str, Any]]],
    road_mask: Optional[np.ndarray],
    min_samples: int = DEPTH_MIN_SAMPLES,
    neighbor_radius: int = DEPTH_NEIGHBOR_RADIUS,
    body_check_mode: str = DEPTH_BODY_CHECK_MODE,
    body_reject_max_road_overlap_ratio: float = DEPTH_BODY_REJECT_MAX_ROAD_OVERLAP_RATIO,
    body_reject_min_offroad_ratio: float = DEPTH_BODY_REJECT_MIN_OFFROAD_RATIO,
) -> bool:
    """Return True iff at least one detection could actually be verified by the
    depth filter. Mirrors the actual decision logic in _check_single_detection:
    requires a usable neighbor band (≥ min_samples) AND a usable target — either
    the contact line OR an enabled off-road body check must hit min_samples.
    """
    if road_mask is None:
        return False
    not_road = ~road_mask
    for detections in hazard_results.values():
        for det in detections:
            hazard_mask = det["mask"].astype(bool)
            off_body = int((hazard_mask & not_road).sum())
            contact_mask = boundary_pixels(hazard_mask) & road_mask
            contact = int(contact_mask.sum())
            body_reject_enabled, _, _ = _should_apply_body_depth_reject(
                det,
                hazard_mask,
                road_mask,
                mode=body_check_mode,
                max_road_overlap_ratio=body_reject_max_road_overlap_ratio,
                min_offroad_ratio=body_reject_min_offroad_ratio,
            )
            # Need at least one usable target
            if contact < min_samples and (
                not body_reject_enabled or off_body < min_samples
            ):
                continue
            # And a usable neighbor band as reference
            band = int(
                (dilate_mask(contact_mask, neighbor_radius) & road_mask & ~hazard_mask).sum()
            )
            if band < min_samples:
                continue
            return True
    return False


def filter_by_depth_consistency(
    hazard_results: Dict[str, List[Dict[str, Any]]],
    road_mask: Optional[np.ndarray],
    depth_map: Optional[np.ndarray],
    tau: float = DEPTH_CONSISTENCY_TOL,
    neighbor_radius: int = DEPTH_NEIGHBOR_RADIUS,
    min_samples: int = DEPTH_MIN_SAMPLES,
    body_check_mode: str = DEPTH_BODY_CHECK_MODE,
    body_reject_max_road_overlap_ratio: float = DEPTH_BODY_REJECT_MAX_ROAD_OVERLAP_RATIO,
    body_reject_min_offroad_ratio: float = DEPTH_BODY_REJECT_MIN_OFFROAD_RATIO,
) -> Dict[str, List[Dict[str, Any]]]:
    """Drop hazard detections whose contact-line depth diverges from nearby road depth.

    Returns the input unchanged (with passthrough metadata attached) when
    `road_mask` or `depth_map` is None.
    """
    if road_mask is None or depth_map is None:
        return {
            category: [{**det, "depth_check": _depth_check_passthrough()} for det in dets]
            for category, dets in hazard_results.items()
        }

    filtered: Dict[str, List[Dict[str, Any]]] = {}
    for category, detections in hazard_results.items():
        kept: List[Dict[str, Any]] = []
        for det in detections:
            checked = _check_single_detection(
                det,
                road_mask=road_mask,
                depth_map=depth_map,
                tau=tau,
                neighbor_radius=neighbor_radius,
                min_samples=min_samples,
                body_check_mode=body_check_mode,
                body_reject_max_road_overlap_ratio=body_reject_max_road_overlap_ratio,
                body_reject_min_offroad_ratio=body_reject_min_offroad_ratio,
            )
            if checked is not None:
                kept.append(checked)
        filtered[category] = kept
    return filtered


class DepthEstimator:
    """Lazy HuggingFace Depth Anything V2 wrapper.

    Output: H x W float32 numpy array, larger value = closer (DA V2 convention).
    """

    def __init__(
        self,
        device: str,
        model_id: str = DEPTH_MODEL_ID,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.device = device
        self.model_id = model_id
        self.dtype = dtype
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(model_id, torch_dtype=dtype)
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def infer(self, image: Image.Image) -> np.ndarray:
        if image.mode != "RGB":
            image = image.convert("RGB")
        w, h = image.size
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, dtype=self.dtype)
        outputs = self.model(pixel_values=pixel_values)
        depth = outputs.predicted_depth
        if depth.ndim == 3:
            depth = depth.unsqueeze(1)
        depth = torch.nn.functional.interpolate(
            depth.float(),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        return depth.detach().cpu().numpy().astype(np.float32)

    def release(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class DA3DepthEstimator:
    """Depth-Anything-3 metric backend reusing an already-deployed DA3 repo.

    Mirrors ``DepthEstimator``'s interface (``infer(PIL.Image)->(H,W) float32`` +
    ``release()``) so it is a drop-in. Loads ``da3metric-large`` via the DA3 source
    tree (``<da3_root>/src`` added to sys.path) and ``<da3_weights>/model.safetensors``
    -- the same lightweight path the collaborator's app uses (model + IO processors
    only; avoids gsplat/open3d/pycolmap). On Jetson Thor this points at the
    already-installed repo so nothing extra is downloaded.

    NOTE on convention: this returns METRIC METERS (larger = FARTHER), the opposite
    sign of the HF DA-V2 backend (larger = closer). The depth-consistency filter
    compares a RELATIVE ``|d - d_neighbor| / |d_neighbor|`` against ``tau``, so both
    sign and absolute scale cancel out -- only ``tau`` may need minor recalibration.
    """

    def __init__(self, device: str, da3_root: str, da3_weights: str,
                 process_res: int = 504, model_name: str = "da3metric-large",
                 process_res_method: str = "upper_bound_resize") -> None:
        if not da3_root or not da3_weights:
            raise ValueError("--depth-backend da3 requires --da3-root and --da3-weights")
        src = Path(da3_root) / "src"
        if not src.is_dir():
            raise FileNotFoundError(f"DA3 source not found: {src}")
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from depth_anything_3.utils.io.input_processor import InputProcessor
        from depth_anything_3.utils.io.output_processor import OutputProcessor
        from safetensors.torch import load_file

        self.device = torch.device(device)
        self.process_res = int(process_res)
        self.process_res_method = process_res_method

        net = create_object(load_config(MODEL_REGISTRY[model_name]))
        net.eval()
        weights = Path(da3_weights) / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"DA3 weights not found: {weights}")
        sd = load_file(str(weights))
        # HF safetensors keys are wrapper-prefixed ("model.backbone..."); strip it.
        sd = {(k[len("model."):] if k.startswith("model.") else k): v
              for k, v in sd.items()}
        net.load_state_dict(sd, strict=False)
        self.net = net.to(self.device)
        self.ip = InputProcessor()
        self.op = OutputProcessor()
        self._autocast_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )

    @torch.inference_mode()
    def infer(self, image: Image.Image) -> np.ndarray:
        if image.mode != "RGB":
            image = image.convert("RGB")
        w, h = image.size
        rgb = np.asarray(image)  # (H, W, 3) uint8 RGB
        imgs_cpu, _, _ = self.ip(
            [rgb], None, None, self.process_res, self.process_res_method,
            num_workers=1, sequential=True, desc=None,
        )
        imgs = imgs_cpu.to(self.device, non_blocking=True)[None].float()
        with torch.autocast(device_type=self.device.type, dtype=self._autocast_dtype):
            raw = self.net(imgs, None, None, [], False, False, "saddle_balanced")
        pred = self.op(raw)
        depth = np.asarray(pred.depth[0], dtype=np.float32)
        if depth.shape[:2] != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return depth.astype(np.float32)

    def release(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def prepare_depth_estimator(args):
    """Build the depth estimator from CLI args (always invoked; not optional).

    --depth-backend hf  -> HuggingFace Depth-Anything-V2 (--depth-model)
    --depth-backend da3 -> deployed Depth-Anything-3 metric (--da3-root/--da3-weights)
    """
    backend = getattr(args, "depth_backend", "hf")
    if backend == "da3":
        return DA3DepthEstimator(
            device=args.device,
            da3_root=getattr(args, "da3_root", None),
            da3_weights=getattr(args, "da3_weights", None),
        )
    model_id = getattr(args, "depth_model", DEPTH_MODEL_ID)
    return DepthEstimator(device=args.device, model_id=model_id)


def save_depth_png(depth_map: np.ndarray, out_path: Path) -> None:
    """Save a colorized depth heatmap PNG.

    Normalizes the input to [0, 255] using its own min/max (per-frame), then
    applies OpenCV's INFERNO colormap. Bright/yellow = closer, dark/purple = farther
    (matches DA V2 convention of larger value = closer).
    """
    if cv2 is None:
        raise RuntimeError(
            "Saving depth PNG requires OpenCV. Install opencv-python."
        )
    d = depth_map.astype(np.float32)
    d_min = float(d.min())
    d_max = float(d.max())
    if d_max - d_min < 1e-6:
        norm = np.zeros_like(d, dtype=np.uint8)
    else:
        norm = ((d - d_min) / (d_max - d_min) * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), colored)
