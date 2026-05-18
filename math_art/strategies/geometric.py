import cv2
import numpy as np
from math_art.image_utils import extract_contours, px_to_math
from math_art.output.equation_formatter import Equation, EquationSet


def _px_seg_to_math(x1, y1, x2, y2, img_shape):
    mx1, my1 = px_to_math(np.array([x1]), np.array([y1]), img_shape)
    mx2, my2 = px_to_math(np.array([x2]), np.array([y2]), img_shape)
    return float(mx1), float(my1), float(mx2), float(my2)


def detect_lines(edges, img_shape) -> list[Equation]:
    raw = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=50, minLineLength=30, maxLineGap=10,
    )
    if raw is None:
        return []

    equations = []
    for i, seg in enumerate(raw):
        x1, y1, x2, y2 = seg[0]
        mx1, my1, mx2, my2 = _px_seg_to_math(x1, y1, x2, y2, img_shape)

        dx = mx2 - mx1
        if abs(dx) < 1e-6:
            desmos = f"x={mx1:.3f}\\{{{min(my1,my2):.3f}\\le y\\le{max(my1,my2):.3f}\\}}"
            params = {"slope": 1e9, "intercept": 0, "x_intercept": mx1}
            domain = (min(my1, my2), max(my1, my2))
        else:
            slope = (my2 - my1) / dx
            intercept = my1 - slope * mx1
            x_lo, x_hi = sorted([mx1, mx2])
            desmos = (
                f"y={slope:.4f}x"
                + (f"+{intercept:.4f}" if intercept >= 0 else f"{intercept:.4f}")
                + f"\\{{{x_lo:.3f}\\le x\\le{x_hi:.3f}\\}}"
            )
            params = {"slope": slope, "intercept": intercept}
            domain = (x_lo, x_hi)

        equations.append(Equation(
            kind="explicit",
            label=f"Line {i+1}",
            desmos_str=desmos,
            domain=domain,
            params=params,
        ))
    return equations


def detect_circles(gray, img_shape) -> list[Equation]:
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=20, param1=50, param2=30,
        minRadius=5, maxRadius=300,
    )
    if circles is None:
        return []

    equations = []
    for i, (px, py, pr) in enumerate(circles[0]):
        cx_arr, cy_arr = px_to_math(np.array([px]), np.array([py]), img_shape)
        cx, cy = float(cx_arr[0]), float(cy_arr[0])
        r = float(pr)
        desmos = f"(x-{cx:.3f})^{{2}}+(y-{cy:.3f})^{{2}}={r:.3f}^{{2}}"
        equations.append(Equation(
            kind="implicit",
            label=f"Circle {i+1}",
            desmos_str=desmos,
            domain=(-r, r),
            params={"shape": "circle", "cx": cx, "cy": cy, "r": r},
        ))
    return equations


def detect_ellipses(contours, img_shape) -> list[Equation]:
    equations = []
    seen = []
    for i, c in enumerate(contours):
        if len(c) < 5:
            continue
        c2 = c.reshape(-1, 1, 2).astype(np.float32)
        (px, py), (MA, ma), angle = cv2.fitEllipse(c2)
        cx_arr, cy_arr = px_to_math(np.array([px]), np.array([py]), img_shape)
        cx, cy = float(cx_arr[0]), float(cy_arr[0])
        a, b = MA / 2, ma / 2

        # skip near-duplicates
        duplicate = any(
            abs(cx - s[0]) < 5 and abs(cy - s[1]) < 5
            for s in seen
        )
        if duplicate:
            continue
        seen.append((cx, cy))

        # near-circular → use circle form
        if abs(a - b) < 2:
            r = (a + b) / 2
            desmos = f"(x-{cx:.3f})^{{2}}+(y-{cy:.3f})^{{2}}={r:.3f}^{{2}}"
            params = {"shape": "circle", "cx": cx, "cy": cy, "r": r}
        elif abs(angle % 90) < 5:
            desmos = (
                f"\\frac{{(x-{cx:.3f})^{{2}}}}{{{a:.3f}^{{2}}}}"
                f"+\\frac{{(y-{cy:.3f})^{{2}}}}{{{b:.3f}^{{2}}}}"
                f"=1"
            )
            params = {"shape": "ellipse", "cx": cx, "cy": cy,
                      "width": 2*a, "height": 2*b, "angle_deg": 0}
        else:
            # general rotated ellipse as implicit quadratic
            theta = np.radians(angle)
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            A = (cos_t/a)**2 + (sin_t/b)**2
            B = 2*cos_t*sin_t*(1/a**2 - 1/b**2)
            C = (sin_t/a)**2 + (cos_t/b)**2
            desmos = (
                f"{A:.5f}(x-{cx:.3f})^{{2}}"
                f"+{B:.5f}(x-{cx:.3f})(y-{cy:.3f})"
                f"+{C:.5f}(y-{cy:.3f})^{{2}}=1"
            )
            params = {"shape": "ellipse", "cx": cx, "cy": cy,
                      "width": 2*a, "height": 2*b, "angle_deg": float(angle)}

        equations.append(Equation(
            kind="implicit",
            label=f"Ellipse {i+1}",
            desmos_str=desmos,
            domain=(-a, a),
            params=params,
        ))
    return equations


def run(preprocessed: dict) -> EquationSet:
    img_shape = preprocessed["original"].shape
    contours = extract_contours(preprocessed["edges"], top_k=20)

    equations = []
    equations += detect_lines(preprocessed["edges"], img_shape)
    equations += detect_circles(preprocessed["gray"], img_shape)
    equations += detect_ellipses(contours, img_shape)
    return equations
