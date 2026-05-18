import numpy as np
from math_art.image_utils import extract_contours, px_to_math
from math_art.output.equation_formatter import Equation, EquationSet


def contour_to_complex(contour, img_shape):
    x, y = contour[:, 0].astype(float), contour[:, 1].astype(float)
    mx, my = px_to_math(x, y, img_shape)
    return mx + 1j * my


def compute_dft_terms(z: np.ndarray, n_terms: int) -> list:
    N = len(z)
    Z = np.fft.fft(z) / N
    freqs = np.fft.fftfreq(N, d=1.0 / (2 * np.pi))  # angular frequencies

    order = np.argsort(-np.abs(Z))
    top = order[:n_terms]

    terms = []
    for k in top:
        terms.append({
            "amplitude": float(np.abs(Z[k])),
            "phase": float(np.angle(Z[k])),
            "frequency": float(freqs[k]),
        })
    return terms


def _terms_to_desmos_str(x_terms, y_terms, idx: int) -> list[str]:
    def fmt_term(term, trig):
        a = f"{term['amplitude']:.4f}"
        f = f"{term['frequency']:.4f}"
        ph = f"{term['phase']:.4f}"
        if abs(term["phase"]) < 1e-6:
            return f"{a}\\{trig}({f}t)"
        return f"{a}\\{trig}({f}t+{ph})"

    x_expr = "+".join(fmt_term(t, "cos") for t in x_terms)
    y_expr = "+".join(fmt_term(t, "sin") for t in y_terms)

    lines = [
        f"x_{{{idx}}}(t)={x_expr}",
        f"y_{{{idx}}}(t)={y_expr}",
        f"(x_{{{idx}}}(t),y_{{{idx}}}(t))",
    ]
    return "\n".join(lines)


def run(preprocessed: dict, n_terms: int = 100) -> EquationSet:
    img_shape = preprocessed["original"].shape
    contours = extract_contours(preprocessed["edges"], top_k=5)

    if not contours:
        return []

    equations = []
    for idx, contour in enumerate(contours, 1):
        if len(contour) < 10:
            continue

        z = contour_to_complex(contour, img_shape)
        actual_terms = min(n_terms, len(z) // 2)
        terms = compute_dft_terms(z, actual_terms)

        # x uses cos, y uses sin of the same phasors
        x_terms = [{"amplitude": t["amplitude"], "phase": t["phase"], "frequency": t["frequency"]} for t in terms]
        y_terms = [{"amplitude": t["amplitude"], "phase": t["phase"] - np.pi / 2, "frequency": t["frequency"]} for t in terms]

        desmos = _terms_to_desmos_str(x_terms, y_terms, idx)

        equations.append(Equation(
            kind="parametric",
            label=f"Fourier contour {idx}",
            desmos_str=desmos,
            domain=(0, 2 * np.pi),
            params={"x_terms": x_terms, "y_terms": y_terms},
        ))

    return equations
