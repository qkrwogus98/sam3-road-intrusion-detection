from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from PIL import Image

from sam3.model import box_ops
from sam3.model.data_misc import FindStage, interpolate
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None


def load_image(image_path: str) -> Image.Image:
    with Image.open(image_path) as img:
        return img.convert("RGB")


def ensure_cv2() -> None:
    if cv2 is None:
        raise RuntimeError(
            "Video/stream input requires OpenCV. This repo needs numpy<2, so "
            "install a compatible pair with: pip install --force-reinstall "
            "'numpy>=1.26,<2' 'opencv-python==4.11.0.86'"
        )


def frame_to_image(frame_bgr: np.ndarray) -> Image.Image:
    ensure_cv2()
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)


def image_to_bgr(image: Image.Image) -> np.ndarray:
    ensure_cv2()
    rgb = np.array(image if image.mode == "RGB" else image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def build_processor(device: str = "cuda", confidence_threshold: float = 0.5,
                    compile_model: bool = False, compile_mode: str = "default",
                    checkpoint_path=None):
    # checkpoint_path set -> load weights from that local sam3.pt and SKIP HuggingFace
    # entirely (build_sam3_image_model only downloads when checkpoint_path is None). The
    # architecture is built from code + the BPE vocab bundled in the repo, so no HF.
    model = build_sam3_image_model(device=device, eval_mode=True,
                                   checkpoint_path=checkpoint_path)
    if compile_model:
        _compile_backbone(model, compile_mode)
    return Sam3Processor(model, device=device, confidence_threshold=confidence_threshold)


def _compile_backbone(model, mode: str) -> None:
    """torch.compile the ViT image encoder -- the heavy per-frame forward.

    Only ``backbone.forward_image`` is compiled. The grounding decode is left
    eager on purpose: its output is gated by a data-dependent ``keep`` mask
    (detections above threshold), so compiling it would force graph breaks and
    fight CUDA graphs without buying much. Compilation is deferred to the first
    real forward; any failure falls back to eager so a compile problem can never
    take down the live pipeline.
    """
    backbone = getattr(model, "backbone", None)
    eager = getattr(backbone, "forward_image", None)
    if eager is None:
        print("Warning: backbone.forward_image not found; skipping torch.compile.")
        return
    try:
        compiled = torch.compile(eager, mode=mode)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"Warning: torch.compile failed ({exc}); using eager backbone.")
        return

    # torch.compile is lazy: the real work happens on the first forward, where a
    # mode like reduce-overhead can still error (e.g. CUDA-graph incompatibility).
    # Guard that first call so any failure permanently reverts to eager instead of
    # killing the live pipeline.
    def safe_forward_image(*args, **kwargs):
        try:
            return compiled(*args, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: compiled backbone forward failed ({exc}); "
                  "reverting to eager for the rest of the run.")
            backbone.forward_image = eager
            return eager(*args, **kwargs)

    backbone.forward_image = safe_forward_image
    print(f"torch.compile enabled on backbone.forward_image (mode={mode}). "
          "First frame will compile (slow); steady-state should be faster.")


def validate_device(device: str) -> None:
    if not device.startswith("cuda"):
        raise RuntimeError(
            "This Task2 SAM3 runtime is configured for GPU execution. "
            "Use --device cuda after fixing CUDA; CPU execution is not supported "
            "because the current SAM3 image model path precomputes CUDA tensors."
        )
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() returned False")
        device_index = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_index)
        print(f"CUDA device ready: cuda:{device_index} ({device_name})")
    except Exception as exc:
        raise RuntimeError(
            "CUDA was requested for SAM3, but PyTorch cannot initialize CUDA. "
            "Fix the NVIDIA driver/CUDA runtime state before running this script. "
            "Do not use --device cpu with this GPU-only SAM3 runtime."
        ) from exc


def processor_amp_context(processor: Sam3Processor):
    use_cuda_amp = str(processor.device).startswith("cuda")
    if use_cuda_amp:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def set_image_once(processor: Sam3Processor, image: Image.Image):
    with torch.inference_mode(), processor_amp_context(processor):
        return processor.set_image(image)


def install_text_embed_cache(processor: Sam3Processor):
    """Memoize ``backbone.forward_text`` on the prompt tuple.

    The hazard/road prompts are fixed for a run, so the 353M-param text encoder
    re-encodes the identical strings every frame -- pure waste. This wraps
    forward_text so each distinct prompt list is encoded once and the cached output
    dict is reused thereafter. forward_text is deterministic (verified), so the
    grounding sees byte-identical text features and detections are unchanged. All
    call sites (road set_text_prompt, batched hazards, cross-frame batch) go through
    forward_text, so this single interception covers them. Returns the cache dict.
    """
    backbone = processor.model.backbone
    if getattr(backbone, "_text_cache_installed", False):
        return backbone._text_embed_cache
    orig = backbone.forward_text
    cache: Dict[tuple, Any] = {}

    def cached_forward_text(captions, *args, **kwargs):
        key = tuple(captions)
        hit = cache.get(key)
        if hit is None:
            hit = orig(captions, *args, **kwargs)
            cache[key] = hit
        return hit

    backbone.forward_text = cached_forward_text
    backbone._orig_forward_text = orig
    backbone._text_embed_cache = cache
    backbone._text_cache_installed = True
    return cache


def offload_text_encoder(processor: Sam3Processor, prompt_lists):
    """Pre-encode every prompt list, then move the text encoder off the GPU.

    After warming the cache for all ``prompt_lists`` the text encoder weights
    (~1.4 GB fp32) are never needed on-device again -- so they are moved to CPU to
    free VRAM, which matters on memory-tight devices (e.g. Jetson Thor's unified
    pool). This is only safe because the prompt set is fixed: a forward_text call
    for an un-cached prompt list after offload would hit CPU-resident weights, so it
    raises instead, signalling that the prompt set changed unexpectedly. Pass every
    list the pipeline uses (see hazards.known_prompt_lists). No accuracy change.
    """
    install_text_embed_cache(processor)
    backbone = processor.model.backbone
    cache = backbone._text_embed_cache
    orig = backbone._orig_forward_text

    with torch.inference_mode(), processor_amp_context(processor):
        for prompts in prompt_lists:
            key = tuple(prompts)
            if key not in cache:
                cache[key] = orig(list(prompts), device=processor.device)

    backbone.language_backbone.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def offloaded_forward_text(captions, *args, **kwargs):
        key = tuple(captions)
        hit = cache.get(key)
        if hit is None:
            raise RuntimeError(
                f"text encoder was offloaded but prompts {key} are not pre-cached; "
                "pre-encode every prompt list before offloading (prompts must be fixed)"
            )
        return hit

    backbone.forward_text = offloaded_forward_text
    return cache


def infer_prompt_from_state(
    processor: Sam3Processor,
    base_state: Dict[str, Any],
    prompt: str,
):
    with torch.inference_mode(), processor_amp_context(processor):
        state = processor.set_text_prompt(prompt=prompt, state=base_state.copy())

    masks = state.get("masks")
    boxes = state.get("boxes")
    scores = state.get("scores")

    if masks is None or boxes is None or scores is None or masks.numel() == 0:
        return []

    masks = masks.detach().float().cpu()
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    masks = masks.numpy()

    boxes = boxes.detach().float().cpu().numpy()
    scores = scores.detach().float().cpu().numpy().reshape(-1)

    detections = []
    for i in range(masks.shape[0]):
        mask = masks[i].astype(bool)
        area = int(mask.sum())
        if area <= 0:
            continue
        detections.append(
            {
                "prompt": prompt,
                "score": float(scores[i]),
                "box": [float(x) for x in boxes[i]],
                "mask": mask,
                "area": area,
            }
        )
    return detections


def infer_prompts_batched(
    processor: Sam3Processor,
    base_state: Dict[str, Any],
    prompts: Sequence[str],
) -> List[List[Dict[str, Any]]]:
    """Run every text prompt in ONE batched grounding forward.

    The SAM3 image backbone is computed once per frame (``set_image_once``); the
    per-prompt cost is the grounding decode. The default ``Sam3Processor`` path
    runs that decode once per prompt (``set_text_prompt`` is hardwired to a single
    image/text id). Here we encode all prompts together, replicate the cached
    image features ``P`` times (``img_ids=[0]*P``), and run a single grounding
    forward over the ``P`` text ids -- ~1.9x faster on the grounding portion with
    detections numerically identical to the serial path (verified against the
    per-prompt output at the operating threshold).

    Returns a list aligned with ``prompts``; each item is that prompt's detection
    list, identical in shape to :func:`infer_prompt_from_state`. Any failure falls
    back to the serial path so a batching edge case can never take down the live
    pipeline.
    """
    prompts = list(prompts)
    if not prompts:
        return []
    try:
        return _infer_prompts_batched(processor, base_state, prompts)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"Warning: batched grounding failed ({exc}); using serial path.")
        return [infer_prompt_from_state(processor, base_state, p) for p in prompts]


def _infer_prompts_batched(processor, base_state, prompts):
    model = processor.model
    device = processor.device
    n_prompts = len(prompts)

    with torch.inference_mode(), processor_amp_context(processor):
        text_outputs = model.backbone.forward_text(prompts, device=device)
        # Shallow-copy backbone_out so the per-frame cached image features stay
        # untouched (they are reused by the road-mask path and the tile pass).
        backbone_out = dict(base_state["backbone_out"])
        backbone_out.update(text_outputs)
        find_input = FindStage(
            img_ids=torch.zeros(n_prompts, device=device, dtype=torch.long),
            text_ids=torch.arange(n_prompts, device=device, dtype=torch.long),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        outputs = model.forward_grounding(
            backbone_out=backbone_out,
            find_input=find_input,
            geometric_prompt=model._get_dummy_prompt(num_prompts=n_prompts),
            find_target=None,
        )

    img_h = base_state["original_height"]
    img_w = base_state["original_width"]
    return [
        _postprocess_batched_prompt(processor, outputs, i, prompts[i], img_h, img_w)
        for i in range(n_prompts)
    ]


def _build_batch_pairs(n_img: int, n_prompt: int, device):
    """Index vectors for an N-image x P-prompt cross product, flattened so that
    pair ``k`` is image ``k // P`` with prompt ``k % P``.

    ``img_ids`` selects which image's cached backbone features each query uses
    (gathered via ``x[img_ids]`` in the model); ``text_ids`` selects which prompt.
    The two are independent, so every (image, prompt) combination rides one
    grounding forward -- generalizing the existing 1-image path (img_ids all zero)
    to N distinct images.
    """
    img_ids = torch.arange(n_img, device=device).repeat_interleave(n_prompt)
    text_ids = torch.arange(n_prompt, device=device).repeat(n_img)
    return img_ids.long(), text_ids.long()


def _free_backbone(state) -> None:
    """Drop a single-image base_state's cached image features (serial fallback)."""
    if isinstance(state, dict):
        state.pop("backbone_out", None)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def infer_image_batch(
    processor: Sam3Processor,
    images: Sequence[Image.Image],
    prompts: Sequence[str],
) -> List[List[List[Dict[str, Any]]]]:
    """Encode N images in ONE backbone pass and run every prompt on every image in
    ONE grounding forward (N x P cross product).

    The image backbone is the heavy per-frame cost (the part torch.compile targets);
    running it once per frame is what starves a single GPU at low batch. Here all N
    frames are stacked through ``set_image_batch`` so the encoder is fed N at a time,
    then the P text prompts decode against all N images in a single grounding pass.

    Returns a list of length N; element ``i`` is a list of length ``len(prompts)``
    where ``[i][p]`` is image ``i``'s detection list for ``prompts[p]`` -- identical
    in shape (and, at the operating threshold, in value) to encoding each image with
    ``set_image`` and running :func:`infer_prompts_batched` on it serially. Any
    failure falls back to that per-image serial path so a batching edge case can
    never take down the live pipeline.
    """
    images = list(images)
    prompts = list(prompts)
    if not images:
        return []
    if not prompts:
        return [[] for _ in images]
    try:
        return _infer_image_batch(processor, images, prompts)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"Warning: batched image inference failed ({exc}); using serial path.")
        out: List[List[List[Dict[str, Any]]]] = []
        for image in images:
            base_state = set_image_once(processor, image)
            try:
                out.append(infer_prompts_batched(processor, base_state, prompts))
            finally:
                _free_backbone(base_state)
        return out


def _infer_image_batch(processor, images, prompts):
    model = processor.model
    device = processor.device
    n_img = len(images)
    n_prompt = len(prompts)
    n_pairs = n_img * n_prompt

    with torch.inference_mode(), processor_amp_context(processor):
        state = processor.set_image_batch(list(images))
        text_outputs = model.backbone.forward_text(list(prompts), device=device)
        # Shallow-copy so the batched image features stay reusable by the caller.
        backbone_out = dict(state["backbone_out"])
        backbone_out.update(text_outputs)
        img_ids, text_ids = _build_batch_pairs(n_img, n_prompt, device)
        find_input = FindStage(
            img_ids=img_ids,
            text_ids=text_ids,
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        outputs = model.forward_grounding(
            backbone_out=backbone_out,
            find_input=find_input,
            geometric_prompt=model._get_dummy_prompt(num_prompts=n_pairs),
            find_target=None,
        )

    heights = state["original_heights"]
    widths = state["original_widths"]
    grid: List[List[List[Dict[str, Any]]]] = [[None] * n_prompt for _ in range(n_img)]
    for k in range(n_pairs):
        img_i = k // n_prompt
        prompt_i = k % n_prompt
        grid[img_i][prompt_i] = _postprocess_batched_prompt(
            processor, outputs, k, prompts[prompt_i], heights[img_i], widths[img_i]
        )
    return grid


def _postprocess_batched_prompt(processor, outputs, index, prompt, img_h, img_w):
    """Mirror Sam3Processor._forward_grounding for one batch element -> detections."""
    device = processor.device
    out_logits = outputs["pred_logits"][index]
    out_bbox = outputs["pred_boxes"][index]
    out_masks = outputs["pred_masks"][index]
    presence_score = outputs["presence_logit_dec"][index].sigmoid().reshape(1, 1)

    out_probs = (out_logits.sigmoid() * presence_score).squeeze(-1)
    keep = out_probs > processor.confidence_threshold
    out_probs = out_probs[keep]
    out_masks = out_masks[keep]
    out_bbox = out_bbox[keep]

    boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
    scale_fct = torch.tensor([img_w, img_h, img_w, img_h], device=device)
    boxes = boxes * scale_fct[None, :]
    out_masks = interpolate(
        out_masks.unsqueeze(1), (img_h, img_w), mode="bilinear", align_corners=False
    ).sigmoid()
    masks = (out_masks[:, 0] > 0.5).detach().cpu().numpy()
    boxes = boxes.detach().float().cpu().numpy()
    scores = out_probs.detach().float().cpu().numpy().reshape(-1)

    detections = []
    for i in range(masks.shape[0]):
        mask = masks[i].astype(bool)
        area = int(mask.sum())
        if area <= 0:
            continue
        detections.append(
            {
                "prompt": prompt,
                "score": float(scores[i]),
                "box": [float(x) for x in boxes[i]],
                "mask": mask,
                "area": area,
            }
        )
    return detections
