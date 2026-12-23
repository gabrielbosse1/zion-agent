"""Visualisation helpers for segmentation results (masks + boxes + labels).

The overlay rendered by :func:`render_overlay` is both a human artefact and the image the
reasoning model sees (attached to tool results as ``llm_images``).  It is therefore designed
to be *usable for coding policies*: every instance is tinted and outlined, labelled with
``#id label score``, marked with a centroid crosshair and its pixel coordinates ``(x, y)``,
and the frame carries a light coordinate grid with pixel tick labels so a vision model can
read and refer to pixel locations directly.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import SegmentationInstance, rle_decode

# Distinct, colour-blind friendly palette (RGB).
PALETTE: list[tuple[int, int, int]] = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
]


def _load_font(size: int):
    """Load a readable TrueType font when available, otherwise Pillow's default font."""
    try:
        from PIL import ImageFont

        for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
            try:
                return ImageFont.truetype(name, max(9, int(size)))
            except Exception:
                continue
    except Exception:  # pragma: no cover
        pass
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=max(9, int(size)))
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def render_overlay(
    image_rgb: np.ndarray,
    instances: list[SegmentationInstance],
    *,
    alpha: float = 0.45,
    draw_boxes: bool = True,
    draw_labels: bool = True,
    draw_grid: bool = True,
    draw_centroids: bool = True,
    max_label_chars: int = 28,
) -> np.ndarray:
    """Draw instance masks, boxes, ids, labels, centroids and a pixel grid over an RGB image.

    Args:
        image_rgb: ``(H, W, 3)`` uint8 image.
        instances: Segmentation instances with RLE masks in image coordinates.
        alpha: Mask blend opacity in ``[0, 1]``.
        draw_boxes / draw_labels: Toggle box outlines and text labels.
        draw_grid: Draw a faint 8x8 coordinate grid with pixel tick labels.
        draw_centroids: Mark each instance centroid with a crosshair and ``(x, y)``.
        max_label_chars: Truncate long labels in the badge text.

    Returns:
        New ``(H, W, 3)`` uint8 image with the same shape (input is not modified).
    """
    from PIL import Image, ImageDraw

    base = np.ascontiguousarray(image_rgb, dtype=np.uint8).copy()
    h, w = base.shape[:2]
    out = base.astype(np.float32)
    for i, inst in enumerate(instances):
        color = PALETTE[i % len(PALETTE)]
        try:
            mask = rle_decode(inst.mask_rle)
        except Exception:
            continue
        if mask.shape != (h, w):
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
        if mask.any():
            col = np.array(color, dtype=np.float32)
            out[mask] = out[mask] * (1.0 - alpha) + col * alpha
    img = np.clip(out, 0, 255).astype(np.uint8)
    if not (draw_boxes or draw_labels or draw_grid or draw_centroids):
        return img

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    font_size = max(10, min(22, int(round(min(w, h) / 32.0))))
    font = _load_font(font_size)
    tick_font = _load_font(max(9, font_size - 2))

    if draw_grid and w >= 80 and h >= 60:
        grid_color = (235, 235, 235)
        step_x = max(20, int(round(w / 8.0)))
        step_y = max(20, int(round(h / 8.0)))
        for gx in range(step_x, w, step_x):
            draw.line([(gx, 0), (gx, h - 1)], fill=grid_color, width=1)
            label = str(gx)
            tb = draw.textbbox((gx + 2, 1), label, font=tick_font)
            draw.rectangle([tb[0] - 1, tb[1] - 1, tb[2] + 1, tb[3] + 1], fill=(0, 0, 0))
            draw.text((gx + 2, 1), label, fill=(255, 255, 255), font=tick_font)
        for gy in range(step_y, h, step_y):
            draw.line([(0, gy), (w - 1, gy)], fill=grid_color, width=1)
            label = str(gy)
            tb = draw.textbbox((1, gy + 1), label, font=tick_font)
            draw.rectangle([tb[0] - 1, tb[1] - 1, tb[2] + 1, tb[3] + 1], fill=(0, 0, 0))
            draw.text((1, gy + 1), label, fill=(255, 255, 255), font=tick_font)

    for i, inst in enumerate(instances):
        color = PALETTE[i % len(PALETTE)]
        x1, y1, x2, y2 = [float(v) for v in inst.bbox_xyxy]
        if draw_boxes:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        if draw_labels:
            label_text = (inst.label or "object")[:max_label_chars]
            text = f"#{i} {label_text} {inst.score:.2f}"
            tx = max(0.0, min(float(x1), w - 8.0))
            ty = max(0.0, float(y1) - font_size - 5.0)
            try:
                tb = draw.textbbox((tx, ty), text, font=font)
                draw.rectangle([tb[0] - 2, tb[1] - 1, min(w - 1, tb[2] + 2), tb[3] + 1], fill=color)
            except Exception:  # pragma: no cover
                pass
            draw.text((tx, ty), text, fill=(0, 0, 0), font=font)
        if draw_centroids:
            cx, cy = [float(v) for v in inst.centroid_px]
            r = max(4, font_size // 3)
            draw.line([(cx - r, cy), (cx + r, cy)], fill=(0, 0, 0), width=3)
            draw.line([(cx, cy - r), (cx, cy + r)], fill=(0, 0, 0), width=3)
            draw.line([(cx - r, cy), (cx + r, cy)], fill=(255, 255, 255), width=1)
            draw.line([(cx, cy - r), (cx, cy + r)], fill=(255, 255, 255), width=1)
            ctext = f"#{i} ({cx:.0f},{cy:.0f})"
            ctx_x = max(0.0, min(cx + r + 2.0, w - 4.0 * len(ctext)))
            ctx_y = max(0.0, min(cy - r - font_size, h - font_size - 2.0))
            try:
                tb = draw.textbbox((ctx_x, ctx_y), ctext, font=tick_font)
                draw.rectangle([tb[0] - 1, tb[1] - 1, tb[2] + 1, tb[3] + 1], fill=(0, 0, 0))
            except Exception:  # pragma: no cover
                pass
            draw.text((ctx_x, ctx_y), ctext, fill=(255, 255, 255), font=tick_font)
    return np.asarray(pil, dtype=np.uint8)


def depth_to_preview(depth: np.ndarray, *, min_m: float | None = None, max_m: float | None = None) -> np.ndarray:
    """Convert a metric depth map to an 8-bit RGB turbo-like preview.

    Invalid pixels (NaN/inf/<=0) are shown black.  Range defaults to the 2nd
    and 98th percentile of valid depths so the preview adapts to the scene.
    """
    d = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0)
    out = np.zeros(d.shape + (3,), dtype=np.uint8)
    if not valid.any():
        return out
    lo = float(np.percentile(d[valid], 2)) if min_m is None else float(min_m)
    hi = float(np.percentile(d[valid], 98)) if max_m is None else float(max_m)
    if hi - lo < 1e-6:
        hi = lo + 1e-3
    t = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    # Smooth blue -> cyan -> green -> yellow -> red ramp.
    r = np.clip(1.6 * t - 0.6, 0, 1)
    g = np.clip(1.6 - abs(2.4 * t - 1.2), 0, 1)
    b = np.clip(1.0 - 1.8 * t, 0, 1)
    rgb = np.stack([r, g, b], axis=-1) * 255.0
    rgb[~valid] = 0
    out = rgb.astype(np.uint8)
    return out


def results_table_rows(instances: list[dict[str, Any] | SegmentationInstance]) -> list[list[str]]:
    """Format instances for display in a table (UI helper)."""
    rows: list[list[str]] = []
    for i, inst in enumerate(instances):
        d = inst.to_dict(include_rle=False) if isinstance(inst, SegmentationInstance) else inst
        sp = d.get("spatial") or {}
        depth = sp.get("median_depth_m")
        cw = sp.get("centroid_world_m")
        cc = sp.get("centroid_camera_m")
        rows.append(
            [
                str(d.get("id", i)),
                str(d.get("label", "")),
                f"{float(d.get('score', 0.0)):.3f}",
                ", ".join(f"{float(v):.0f}" for v in d.get("bbox_xyxy", [])),
                f"{depth:.3f}" if depth is not None else "-",
                ", ".join(f"{float(v):.3f}" for v in cc) if cc else "-",
                ", ".join(f"{float(v):.3f}" for v in cw) if cw else "-",
            ]
        )
    return rows
