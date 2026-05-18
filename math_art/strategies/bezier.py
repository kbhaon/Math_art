import os
import shutil
import struct
import subprocess
import tempfile
import numpy as np

from math_art.image_utils import px_to_math
from math_art.output.equation_formatter import Equation, EquationSet


def _check_potrace():
    if shutil.which("potrace") is None:
        raise RuntimeError(
            "potrace not found. Install with: sudo apt install potrace\n"
            "Falling back to fourier strategy."
        )


def _write_pbm(binary_img, path: str) -> None:
    h, w = binary_img.shape
    with open(path, "wb") as f:
        f.write(f"P4\n{w} {h}\n".encode())
        # PBM P4: 1=black, 0=white — invert since binary_img has 255=foreground
        row_bytes = (w + 7) // 8
        for row in binary_img:
            packed = bytearray(row_bytes)
            for bit_idx, pixel in enumerate(row):
                if pixel == 0:  # white in binary_inv = black in PBM
                    packed[bit_idx // 8] |= 1 << (7 - (bit_idx % 8))
            f.write(bytes(packed))


def _run_potrace(pbm_path: str, svg_path: str) -> None:
    result = subprocess.run(
        ["potrace", pbm_path, "--svg", "-o", svg_path,
         "--alphamax", "1.0", "--opttolerance", "0.2"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"potrace failed: {result.stderr}")


def _parse_svg_paths(svg_path: str, img_shape: tuple) -> list[Equation]:
    try:
        from svgpathtools import svg2paths
    except ImportError:
        raise RuntimeError("svgpathtools not installed: pip install svgpathtools")

    paths, _ = svg2paths(svg_path)
    h = img_shape[0]
    equations = []
    seg_idx = 0

    for path in paths:
        for seg in path:
            seg_type = type(seg).__name__

            if seg_type == "CubicBezier":
                pts = [seg.start, seg.control1, seg.control2, seg.end]
            elif seg_type == "QuadraticBezier":
                pts = [seg.start, seg.control, seg.end]
            elif seg_type == "Line":
                pts = [seg.start, seg.end]
            else:
                continue

            # svgpathtools uses complex numbers; SVG y is flipped vs math
            control_points = []
            for p in pts:
                px, py = p.real, p.imag
                mx, my = px_to_math(np.array([px]), np.array([py]), img_shape)
                control_points.append([float(mx), float(my)])

            if len(control_points) == 4:
                desmos = _cubic_bezier_desmos(control_points, seg_idx)
            elif len(control_points) == 3:
                desmos = _quad_bezier_desmos(control_points, seg_idx)
            else:
                desmos = _line_desmos(control_points, seg_idx)

            equations.append(Equation(
                kind="bezier",
                label=f"Bezier segment {seg_idx+1} ({seg_type})",
                desmos_str=desmos,
                domain=(0, 1),
                params={"control_points": control_points},
            ))
            seg_idx += 1

    return equations


def _cubic_bezier_desmos(pts, idx: int) -> str:
    def fmt(p):
        return f"{p:.4f}"
    p = pts
    x_expr = (f"(1-t)^{{3}}({fmt(p[0][0])})"
               f"+3(1-t)^{{2}}t({fmt(p[1][0])})"
               f"+3(1-t)t^{{2}}({fmt(p[2][0])})"
               f"+t^{{3}}({fmt(p[3][0])})")
    y_expr = (f"(1-t)^{{3}}({fmt(p[0][1])})"
               f"+3(1-t)^{{2}}t({fmt(p[1][1])})"
               f"+3(1-t)t^{{2}}({fmt(p[2][1])})"
               f"+t^{{3}}({fmt(p[3][1])})")
    return f"({x_expr},{y_expr})\\{{0\\le t\\le1\\}}"


def _quad_bezier_desmos(pts, idx: int) -> str:
    def fmt(p):
        return f"{p:.4f}"
    p = pts
    x_expr = (f"(1-t)^{{2}}({fmt(p[0][0])})"
               f"+2(1-t)t({fmt(p[1][0])})"
               f"+t^{{2}}({fmt(p[2][0])})")
    y_expr = (f"(1-t)^{{2}}({fmt(p[0][1])})"
               f"+2(1-t)t({fmt(p[1][1])})"
               f"+t^{{2}}({fmt(p[2][1])})")
    return f"({x_expr},{y_expr})\\{{0\\le t\\le1\\}}"


def _line_desmos(pts, idx: int) -> str:
    p = pts
    x_expr = f"(1-t)({p[0][0]:.4f})+t({p[1][0]:.4f})"
    y_expr = f"(1-t)({p[0][1]:.4f})+t({p[1][1]:.4f})"
    return f"({x_expr},{y_expr})\\{{0\\le t\\le1\\}}"


def run(preprocessed: dict) -> EquationSet:
    _check_potrace()

    img_shape = preprocessed["original"].shape

    with tempfile.TemporaryDirectory() as tmpdir:
        pbm_path = os.path.join(tmpdir, "input.pbm")
        svg_path = os.path.join(tmpdir, "output.svg")

        _write_pbm(preprocessed["binary"], pbm_path)
        _run_potrace(pbm_path, svg_path)
        equations = _parse_svg_paths(svg_path, img_shape)

    return equations
