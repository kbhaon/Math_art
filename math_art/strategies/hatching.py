import numpy as np
import cv2
from math_art.image_utils import px_to_math
from math_art.output.equation_formatter import Equation, EquationSet


# Density → minimum spacing between hatch lines in pixels
def _density_to_spacing(density: float) -> float:
    density = max(0.0, min(1.0, density))
    return 2.0 + (1.0 - density) * 8.0  # 2px (dense) → 10px (sparse)


def _scan_lines_at_angle(gray_inv: np.ndarray, angle_deg: float, spacing: float) -> list[tuple]:
    """
    Walk parallel lines at `angle_deg` across the image.
    For each line, find runs of dark pixels and return them as math-coord segments.
    Returns list of (x0, y0, x1, y1) in pixel coords.
    """
    h, w = gray_inv.shape
    angle_rad = np.radians(angle_deg)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

    # Perpendicular direction to the hatch lines
    perp_x, perp_y = -sin_a, cos_a

    # Range of the perpendicular offset across the image corners
    corners = [(0, 0), (w, 0), (0, h), (w, h)]
    offsets = [px * perp_x + py * perp_y for px, py in corners]
    off_min, off_max = min(offsets), max(offsets)

    segments = []
    off = off_min
    while off <= off_max:
        # Anchor point on the line at this offset
        anchor_x = perp_x * off
        anchor_y = perp_y * off

        # Walk along the hatch direction across the image bounding box
        # t_min / t_max: how far along (cos_a, sin_a) to walk
        ts = []
        if abs(cos_a) > 1e-6:
            ts += [(0 - anchor_x) / cos_a, (w - anchor_x) / cos_a]
        if abs(sin_a) > 1e-6:
            ts += [(0 - anchor_y) / sin_a, (h - anchor_y) / sin_a]
        if not ts:
            off += spacing
            continue
        ts.sort()
        t_min, t_max = ts[0], ts[-1]

        # Sample along the line at 1-pixel steps
        n_samples = max(int(t_max - t_min), 1)
        t_vals = np.linspace(t_min, t_max, n_samples)
        sample_x = (anchor_x + cos_a * t_vals).astype(int)
        sample_y = (anchor_y + sin_a * t_vals).astype(int)

        valid = (sample_x >= 0) & (sample_x < w) & (sample_y >= 0) & (sample_y < h)
        sample_x = sample_x[valid]
        sample_y = sample_y[valid]
        t_vals = t_vals[valid]

        if len(sample_x) == 0:
            off += spacing
            continue

        darkness = gray_inv[sample_y, sample_x] / 255.0  # 0=white, 1=black
        threshold = 0.3

        # Find contiguous runs above threshold
        in_run = False
        run_start_idx = 0
        for i, d in enumerate(darkness):
            if d >= threshold and not in_run:
                in_run = True
                run_start_idx = i
            elif d < threshold and in_run:
                in_run = False
                _add_segment(segments, sample_x, sample_y, run_start_idx, i - 1)
        if in_run:
            _add_segment(segments, sample_x, sample_y, run_start_idx, len(darkness) - 1)

        off += spacing

    return segments


def _add_segment(segments, xs, ys, i0, i1):
    if i1 - i0 < 2:
        return
    segments.append((float(xs[i0]), float(ys[i0]), float(xs[i1]), float(ys[i1])))


def _contour_hatch(gray_inv: np.ndarray, spacing: float) -> list[tuple]:
    """Hatch lines that follow the gradient direction (contour-following style)."""
    sobelx = cv2.Sobel(gray_inv, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray_inv, cv2.CV_64F, 0, 1, ksize=3)
    angle_map = np.degrees(np.arctan2(sobely, sobelx))  # per-pixel angle

    h, w = gray_inv.shape
    segments = []
    # Sample seed points across the image
    seed_spacing = max(int(spacing * 2), 4)
    for sy in range(0, h, seed_spacing):
        for sx in range(0, w, seed_spacing):
            if gray_inv[sy, sx] < 80:
                continue
            # Follow the tangent direction (perpendicular to gradient)
            ang = angle_map[sy, sx] + 90.0
            ang_rad = np.radians(ang)
            cos_a, sin_a = np.cos(ang_rad), np.sin(ang_rad)
            # Walk up to 30px each direction
            pts = [(sx, sy)]
            for step in range(1, 30):
                nx = int(sx + cos_a * step)
                ny = int(sy + sin_a * step)
                if 0 <= nx < w and 0 <= ny < h and gray_inv[ny, nx] >= 80:
                    pts.append((nx, ny))
                else:
                    break
            for step in range(1, 30):
                nx = int(sx - cos_a * step)
                ny = int(sy - sin_a * step)
                if 0 <= nx < w and 0 <= ny < h and gray_inv[ny, nx] >= 80:
                    pts.insert(0, (nx, ny))
                else:
                    break
            if len(pts) >= 5:
                x0, y0 = pts[0]
                x1, y1 = pts[-1]
                segments.append((float(x0), float(y0), float(x1), float(y1)))
    return segments


def _segments_to_equations(segments, img_shape, angle_deg: float, lw: float = 0.5) -> list[Equation]:
    equations = []
    slope = np.tan(np.radians(angle_deg)) if abs(angle_deg % 90) > 0.5 else None

    for i, (px0, py0, px1, py1) in enumerate(segments):
        mx0_arr, my0_arr = px_to_math(np.array([px0]), np.array([py0]), img_shape)
        mx1_arr, my1_arr = px_to_math(np.array([px1]), np.array([py1]), img_shape)
        mx0, my0 = float(mx0_arr[0]), float(my0_arr[0])
        mx1, my1 = float(mx1_arr[0]), float(my1_arr[0])

        x_lo, x_hi = sorted([mx0, mx1])

        if slope is None or abs(mx1 - mx0) < 1e-3:
            desmos = f"x={mx0:.3f}\\{{{min(my0,my1):.3f}\\le y\\le{max(my0,my1):.3f}\\}}"
        else:
            intercept = my0 - slope * mx0
            sign = "+" if intercept >= 0 else ""
            desmos = (
                f"y={slope:.5f}x{sign}{intercept:.3f}"
                f"\\{{{x_lo:.3f}\\le x\\le{x_hi:.3f}\\}}"
            )

        equations.append(Equation(
            kind="hatch",
            label=f"Hatch {i+1}",
            desmos_str=desmos,
            domain=(x_lo, x_hi),
            params={"x0": mx0, "y0": my0, "x1": mx1, "y1": my1, "linewidth": lw},
        ))
    return equations


def run(
    preprocessed: dict,
    angle_deg: float = 45.0,
    style: str = "single",
    density: float = 0.7,
) -> EquationSet:
    gray = preprocessed["gray"]
    img_shape = preprocessed["original"].shape
    spacing = _density_to_spacing(density)

    # Invert so dark image pixels = high value = more hatching
    gray_inv = cv2.bitwise_not(gray)

    equations = []

    if style == "contour":
        segments = _contour_hatch(gray_inv, spacing)
        equations += _segments_to_equations(segments, img_shape, angle_deg, lw=0.5)

    elif style == "cross":
        segs1 = _scan_lines_at_angle(gray_inv, angle_deg, spacing)
        segs2 = _scan_lines_at_angle(gray_inv, angle_deg + 90.0, spacing)
        equations += _segments_to_equations(segs1, img_shape, angle_deg, lw=0.5)
        equations += _segments_to_equations(segs2, img_shape, angle_deg + 90.0, lw=0.4)

    else:  # single
        segments = _scan_lines_at_angle(gray_inv, angle_deg, spacing)
        equations += _segments_to_equations(segments, img_shape, angle_deg, lw=0.5)

    return equations
