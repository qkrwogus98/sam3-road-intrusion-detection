"""Generate evidence diagrams for the depth-consistency filter design spec.

Run from repo root:
    python docs/superpowers/specs/images/2026-05-28-depth-consistency/generate_diagrams.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).parent


# ---------------------------------------------------------------------------
# Figure 1: C-strategy geometry — perimeter ∩ road vs nearby road pixels
# ---------------------------------------------------------------------------
def fig_c_strategy_geometry() -> None:
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    ax.axis("off")

    # Road mask (gray polygon — perspective trapezoid)
    road = patches.Polygon(
        [(1.2, 0.5), (8.8, 0.5), (6.2, 5.0), (3.8, 5.0)],
        closed=True,
        facecolor="#bfbfbf",
        edgecolor="#404040",
        linewidth=1.2,
        label="Road ROI (SAM3)",
    )
    ax.add_patch(road)

    # Hazard candidate (red blob partially on road)
    theta = np.linspace(0, 2 * np.pi, 60)
    cx, cy, rx, ry = 5.0, 2.4, 1.1, 0.55
    blob_x = cx + rx * np.cos(theta) + 0.08 * np.sin(3 * theta)
    blob_y = cy + ry * np.sin(theta) + 0.05 * np.cos(2 * theta)
    hazard = patches.Polygon(
        np.column_stack([blob_x, blob_y]),
        closed=True,
        facecolor="#e74c3c",
        edgecolor="#7a1f15",
        alpha=0.75,
        linewidth=1.5,
        label="Hazard candidate mask",
    )
    ax.add_patch(hazard)

    # Contact line — points on hazard perimeter that lie on road (highlighted yellow)
    # For this stylized diagram, the bottom arc of the blob is the contact line.
    contact_t = np.linspace(np.pi, 2 * np.pi, 25)
    contact_x = cx + rx * np.cos(contact_t)
    contact_y = cy + ry * np.sin(contact_t)
    ax.plot(
        contact_x,
        contact_y,
        color="#f1c40f",
        linewidth=4.5,
        solid_capstyle="round",
        label="Contact line: perimeter ∩ road",
    )

    # Neighbor sampling band (dilation of contact pixels intersected w/ road)
    band_t = np.linspace(np.pi - 0.15, 2 * np.pi + 0.15, 50)
    inner_x = cx + (rx + 0.05) * np.cos(band_t)
    inner_y = cy + (ry + 0.05) * np.sin(band_t)
    outer_x = cx + (rx + 0.65) * np.cos(band_t)
    outer_y = cy + (ry + 0.45) * np.sin(band_t)
    band = patches.Polygon(
        np.concatenate(
            [np.column_stack([inner_x, inner_y]), np.column_stack([outer_x, outer_y])[::-1]]
        ),
        closed=True,
        facecolor="#3498db",
        edgecolor="#1f4e79",
        alpha=0.35,
        linewidth=1.0,
        linestyle="--",
        label="Neighbor road band (radius R)",
    )
    ax.add_patch(band)

    # Arrows / annotations
    ax.annotate(
        "depth(contact)",
        xy=(4.2, 1.9),
        xytext=(0.5, 1.0),
        fontsize=11,
        color="#7a1f15",
        arrowprops=dict(arrowstyle="->", color="#7a1f15", lw=1.2),
    )
    ax.annotate(
        "depth(nearby road)",
        xy=(6.2, 1.7),
        xytext=(8.6, 0.9),
        fontsize=11,
        color="#1f4e79",
        ha="right",
        arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.2),
    )

    # Title and legend
    ax.set_title(
        "C-strategy: 3D consistency check via contact-line vs nearby road depth",
        fontsize=13,
        pad=12,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=9)

    # Caption box
    caption = (
        "Reject the hazard candidate if median depth of the yellow contact line\n"
        "diverges from median depth of the blue neighbor band by more than τ."
    )
    ax.text(
        0.5,
        6.6,
        caption,
        transform=ax.transData,
        fontsize=10,
        color="#222",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fdf6d4", edgecolor="#aaa", linewidth=0.6),
    )

    out = OUT_DIR / "fig1_c_strategy_geometry.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


# ---------------------------------------------------------------------------
# Figure 2: Pipeline placement + lazy invocation
# ---------------------------------------------------------------------------
def fig_pipeline_lazy() -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def box(x, y, w, h, label, color, text_color="#111"):
        b = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor=color,
            edgecolor="#333",
            linewidth=1.0,
        )
        ax.add_patch(b)
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=10,
            color=text_color,
            wrap=True,
        )

    def arrow(x1, y1, x2, y2, color="#333"):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="->",
                mutation_scale=14,
                color=color,
                linewidth=1.2,
            )
        )

    # Linear pipeline
    steps = [
        ("set_image_once\n(SAM3 backbone)", "#dfe6f0"),
        ("get_road_mask\n(cache 300s)", "#dfe6f0"),
        ("detect_hazard_evidence", "#dfe6f0"),
        ("filter_by_road_roi\n(2D overlap)", "#dfe6f0"),
        ("filter_by_depth_consistency\n(NEW — 3D)", "#ffe2a8"),
        ("limit_hazard_detections", "#dfe6f0"),
        ("YOLO vehicle suppress\n(optional)", "#dfe6f0"),
        ("temporal confirmation", "#dfe6f0"),
    ]
    x0, y0, w, h, gap = 0.2, 5.6, 2.3, 1.0, 0.35
    centers = []
    for i, (label, color) in enumerate(steps):
        row = i // 4
        col = i % 4
        x = x0 + col * (w + gap)
        y = y0 - row * (h + 1.3)
        box(x, y, w, h, label, color)
        centers.append((x + w / 2, y + h / 2, x, y, w, h))

    # Connect with arrows (left to right on top row, then wrap)
    for i in range(len(centers) - 1):
        x1c, y1c, x1, y1, w1, h1 = centers[i]
        x2c, y2c, x2, y2, w2, h2 = centers[i + 1]
        if y1c == y2c:
            arrow(x1 + w1, y1c, x2, y2c)
        else:
            # wrap arrow
            arrow(x1 + w1 / 2, y1, x1 + w1 / 2, y1 - 0.4)
            arrow(x1 + w1 / 2, y1 - 0.4, x2 + w2 / 2, y2 + h2 + 0.4)
            arrow(x2 + w2 / 2, y2 + h2 + 0.4, x2 + w2 / 2, y2 + h2)

    # Lazy invocation callout
    callout_x, callout_y = 6.6, 2.0
    cb = FancyBboxPatch(
        (callout_x, callout_y),
        4.2,
        1.6,
        boxstyle="round,pad=0.15,rounding_size=0.2",
        facecolor="#fff8e1",
        edgecolor="#d4a017",
        linewidth=1.2,
    )
    ax.add_patch(cb)
    ax.text(
        callout_x + 2.1,
        callout_y + 1.25,
        "Lazy invocation (D5)",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color="#7a5b00",
    )
    ax.text(
        callout_x + 0.15,
        callout_y + 0.85,
        "• depth_map computed only if filter_by_road_roi\n"
        "  has surviving detections (any category)\n"
        "• 1 frame → 1 depth inference, shared by all\n"
        "  candidates in that frame",
        ha="left",
        va="top",
        fontsize=9,
        color="#5b4400",
    )
    # arrow from callout to NEW step
    new_step = centers[4]
    arrow(callout_x + 0.5, callout_y + 1.6, new_step[0], new_step[1] - new_step[5] / 2 - 0.05, color="#d4a017")

    ax.set_title(
        "Pipeline placement of filter_by_depth_consistency",
        fontsize=13,
        pad=10,
    )

    out = OUT_DIR / "fig2_pipeline_lazy_invocation.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


# ---------------------------------------------------------------------------
# Figure 3: Depth model trade-off snapshot for D4
# ---------------------------------------------------------------------------
def fig_model_tradeoff() -> None:
    models = [
        ("DA V2 Small\n(chosen)", 25, 40, "Apache-2.0", "#2ecc71"),
        ("DA V2 Base", 97, 90, "CC-BY-NC", "#95a5a6"),
        ("DA V2 Large", 335, 200, "CC-BY-NC", "#95a5a6"),
        ("DA3 Base", 135, 110, "Apache-2.0", "#3498db"),
        ("UniDepth V2-S\n(metric)", 25, 55, "CC-BY-NC", "#95a5a6"),
        ("Marigold v1.1\n(diffusion)", 870, 3500, "OpenRAIL++", "#e74c3c"),
    ]
    names = [m[0] for m in models]
    params = [m[1] for m in models]
    latency = [m[2] for m in models]
    colors = [m[4] for m in models]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(params, latency, s=240, c=colors, edgecolors="#222", linewidths=1.2, zorder=3)
    for name, p, l in zip(names, params, latency):
        ax.annotate(
            name,
            (p, l),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9.5,
            color="#222",
        )

    # real-time budget shading
    ax.axhspan(0, 100, color="#e8f8ee", alpha=0.6, zorder=0)
    ax.text(950, 60, "real-time budget\n(≤100ms / frame)", color="#1e7a3a", fontsize=9, ha="right")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Parameters (M, log)")
    ax.set_ylabel("Inference latency per frame (ms, log, RTX-class GPU, FP16)")
    ax.set_title("D4: depth-model trade-off (params × latency)\nGreen = Apache-2.0 + real-time, gray = non-commercial license")
    ax.grid(True, which="both", alpha=0.3)

    out = OUT_DIR / "fig3_depth_model_tradeoff.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


# ---------------------------------------------------------------------------
# Figure 4: Algorithm steps — contact line + neighbor band extraction
#           (supports D6, D7, D8, D9, D10)
# ---------------------------------------------------------------------------
def fig_algorithm_steps() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))

    # Common synthetic scene: road trapezoid + hazard ellipse
    road_poly = np.array([(1.0, 0.5), (8.0, 0.5), (5.8, 4.5), (3.2, 4.5)])

    cx, cy, rx, ry = 4.5, 2.2, 1.1, 0.55
    theta = np.linspace(0, 2 * np.pi, 100)
    hazard_x = cx + rx * np.cos(theta) + 0.08 * np.sin(3 * theta)
    hazard_y = cy + ry * np.sin(theta) + 0.05 * np.cos(2 * theta)

    def draw_road_and_hazard(ax, hazard_fill="#e74c3c", hazard_alpha=0.75):
        ax.set_xlim(0, 9)
        ax.set_ylim(0, 5.2)
        ax.set_aspect("equal")
        ax.axis("off")
        road = patches.Polygon(road_poly, closed=True, facecolor="#cfcfcf",
                               edgecolor="#404040", linewidth=1.0)
        ax.add_patch(road)
        hazard = patches.Polygon(
            np.column_stack([hazard_x, hazard_y]),
            closed=True,
            facecolor=hazard_fill,
            edgecolor="#7a1f15",
            alpha=hazard_alpha,
            linewidth=1.2,
        )
        ax.add_patch(hazard)

    # -- Panel 1: hazard mask
    ax = axes[0]
    draw_road_and_hazard(ax)
    ax.set_title("Step 0\nHazard mask on road", fontsize=11)

    # -- Panel 2: 1px perimeter (D6 first half)
    ax = axes[1]
    draw_road_and_hazard(ax, hazard_fill="#f7c5c0", hazard_alpha=0.45)
    ax.plot(hazard_x, hazard_y, color="#7a1f15", linewidth=2.5)
    ax.set_title("Step (a-1)\nboundary(hazard)\n— 1px perimeter", fontsize=11)

    # -- Panel 3: perimeter ∩ road = contact line (D6 second half)
    ax = axes[2]
    draw_road_and_hazard(ax, hazard_fill="#f7c5c0", hazard_alpha=0.45)
    # bottom half of ellipse where it lies on road
    contact_t = np.linspace(np.pi, 2 * np.pi, 50)
    contact_x = cx + rx * np.cos(contact_t)
    contact_y = cy + ry * np.sin(contact_t)
    ax.plot(contact_x, contact_y, color="#f1c40f", linewidth=5,
            solid_capstyle="round")
    ax.set_title("Step (a-2)\ncontact = perimeter ∩ road\n(yellow)", fontsize=11)

    # -- Panel 4: dilate(contact, R) ∩ road \ hazard = neighbor band (D7)
    #             + D12 off-road body region
    ax = axes[3]
    draw_road_and_hazard(ax, hazard_fill="#f7c5c0", hazard_alpha=0.45)
    # contact band (yellow)
    ax.plot(contact_x, contact_y, color="#f1c40f", linewidth=5,
            solid_capstyle="round")
    # neighbor band (dilated by R)
    band_t = np.linspace(np.pi - 0.18, 2 * np.pi + 0.18, 60)
    inner_x = cx + (rx + 0.06) * np.cos(band_t)
    inner_y = cy + (ry + 0.06) * np.sin(band_t)
    outer_x = cx + (rx + 0.70) * np.cos(band_t)
    outer_y = cy + (ry + 0.45) * np.sin(band_t)
    band = patches.Polygon(
        np.concatenate([np.column_stack([inner_x, inner_y]),
                        np.column_stack([outer_x, outer_y])[::-1]]),
        closed=True, facecolor="#3498db", edgecolor="#1f4e79",
        alpha=0.40, linewidth=1.0, linestyle="--",
    )
    ax.add_patch(band)
    # D12: off-road body — annotate the upper portion of hazard that sits outside road
    # Diagonal hatch overlay representing hazard ∩ ¬road
    off_t = np.linspace(0, np.pi, 50)
    off_x = cx + rx * np.cos(off_t)
    off_y = cy + ry * np.sin(off_t)
    ax.fill_between(off_x, off_y, np.full_like(off_y, cy),
                    where=off_y > cy, color="#9b59b6", alpha=0.30,
                    hatch="///", edgecolor="#5b2c6f", linewidth=0.5)
    ax.set_title("Step (b)+(f)\nneighbor band (blue)\n+ off-road body (purple hatch, D12)",
                 fontsize=10)

    # Bottom annotation strip (D8, D9, D10, D12)
    fig.text(
        0.5, 0.04,
        "Step (c) median depth.  "
        "Step (d) rel_diff_contact ≤ τ=0.15 AND  "
        "Step (f) [D12] rel_diff_off_body ≤ τ → ACCEPT, else REJECT.  "
        "Step (e) both contact and off-body < 20 px → fallback ACCEPT.",
        ha="center", va="bottom", fontsize=9.5, color="#222",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fdf6d4",
                  edgecolor="#aaa", linewidth=0.6),
    )

    fig.suptitle(
        "Algorithm steps for filter_by_depth_consistency (with D12 off-road body check)",
        fontsize=13.5, y=0.99,
    )
    plt.subplots_adjust(top=0.84, bottom=0.18)
    out = OUT_DIR / "fig4_algorithm_steps.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    fig_c_strategy_geometry()
    fig_pipeline_lazy()
    fig_model_tradeoff()
    fig_algorithm_steps()
    print("\nDone.")
