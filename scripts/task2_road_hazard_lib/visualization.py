from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw


def draw_text_bbox(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str):
    if hasattr(draw, "textbbox"):
        return draw.textbbox(xy, text)
    width, height = draw.textsize(text)
    x, y = xy
    return x, y, x + width, y + height


def render_overlay(
    image: Image.Image,
    road_mask,
    hazard_results,
    frame_label: Optional[str] = None,
) -> Image.Image:
    img = np.array(image).astype(np.float32)
    canvas = img.copy()

    color_map = {
        "road": (0, 170, 255),
        "road_water": (0, 0, 255),
        "road_rock": (255, 128, 0),
        "road_soil_or_mud": (128, 64, 0),
        "road_fallen_tree": (0, 200, 0),
        "road_person": (255, 0, 255),
    }

    if road_mask is not None:
        overlay = np.zeros_like(canvas)
        overlay[road_mask] = color_map["road"]
        canvas = np.where(road_mask[:, :, None], canvas * 0.6 + overlay * 0.4, canvas)

    for category, detections in hazard_results.items():
        for det in detections:
            color = np.array(color_map.get(category, (255, 0, 0)), dtype=np.float32)
            mask = det["mask"]
            overlay = np.zeros_like(canvas)
            overlay[mask] = color
            canvas = np.where(mask[:, :, None], canvas * 0.5 + overlay * 0.5, canvas)

    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_img)

    if frame_label:
        text_box = draw_text_bbox(draw, (8, 8), frame_label)
        pad = 4
        draw.rectangle(
            (
                text_box[0] - pad,
                text_box[1] - pad,
                text_box[2] + pad,
                text_box[3] + pad,
            ),
            fill=(0, 0, 0),
        )
        draw.text((8, 8), frame_label, fill=(255, 255, 255))

    for category, detections in hazard_results.items():
        for det in detections:
            box = [int(round(x)) for x in det["box"]]
            draw.rectangle(box, outline=color_map.get(category, (255, 0, 0)), width=3)
            tid = det.get("track_id")
            text = (
                f"{category}#{tid} {det['score']:.2f}"
                if tid is not None
                else f"{category} {det['score']:.2f}"
            )
            draw.text(
                (box[0] + 4, box[1] + 4),
                text,
                fill=(255, 255, 255),
            )
    return pil_img


def overlay_masks(image: Image.Image, road_mask, hazard_results, output_path: str):
    pil_img = render_overlay(image, road_mask, hazard_results)
    pil_img.save(output_path)
    return output_path
