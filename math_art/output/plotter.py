import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend; main.py switches to TkAgg if needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from math_art.output.equation_formatter import EquationSet


def render_preview(
    eq_set: EquationSet,
    original_img,
    save_path: str = None,
    show: bool = True,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
    fig.patch.set_facecolor("white")

    ax1.imshow(original_img)
    ax1.set_title("Original", fontsize=12)
    ax1.axis("off")

    ax2.set_facecolor("white")
    ax2.set_aspect("equal")
    ax2.set_title("Math Art Reconstruction", fontsize=12)
    ax2.axis("off")

    for eq in eq_set:
        _draw_equation(ax2, eq)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        import sys
        print(f"Plot saved to {save_path}", file=sys.stderr)

    if show:
        plt.show()
    else:
        plt.close(fig)


def _draw_equation(ax, eq) -> None:
    p = eq.params

    if eq.kind == "parametric":
        t = np.linspace(eq.domain[0], eq.domain[1], 2000)
        try:
            x_vals = _eval_parametric(t, p.get("x_terms", []))
            y_vals = _eval_parametric(t, p.get("y_terms", []))
            ax.plot(x_vals, y_vals, "k-", linewidth=0.8)
        except Exception:
            pass

    elif eq.kind == "implicit" and p.get("shape") == "circle":
        circle = mpatches.Circle(
            (p["cx"], p["cy"]), p["r"],
            fill=False, edgecolor="black", linewidth=0.9,
        )
        ax.add_patch(circle)

    elif eq.kind == "implicit" and p.get("shape") == "ellipse":
        ellipse = mpatches.Ellipse(
            (p["cx"], p["cy"]), p["width"], p["height"],
            angle=p.get("angle_deg", 0),
            fill=False, edgecolor="black", linewidth=0.9,
        )
        ax.add_patch(ellipse)

    elif eq.kind == "explicit":
        x0, x1 = eq.domain
        if abs(p.get("slope", 0)) > 1e6:
            ax.axvline(x=p["x_intercept"], color="black", linewidth=0.8)
        else:
            xs = np.array([x0, x1])
            ys = p["slope"] * xs + p["intercept"]
            ax.plot(xs, ys, "k-", linewidth=0.8)

    elif eq.kind == "hatch":
        x0, y0 = p["x0"], p["y0"]
        x1, y1 = p["x1"], p["y1"]
        lw = p.get("linewidth", 0.5)
        ax.plot([x0, x1], [y0, y1], "k-", linewidth=lw, alpha=0.85)

    elif eq.kind == "bezier":
        t = np.linspace(0, 1, 300)
        pts = np.array(p["control_points"])  # shape (4, 2) for cubic
        if len(pts) == 4:
            x_vals = (_cubic_bezier(t, pts[:, 0]))
            y_vals = (_cubic_bezier(t, pts[:, 1]))
        elif len(pts) == 3:
            x_vals = _quad_bezier(t, pts[:, 0])
            y_vals = _quad_bezier(t, pts[:, 1])
        else:
            x_vals = np.array([pts[0, 0], pts[-1, 0]])
            y_vals = np.array([pts[0, 1], pts[-1, 1]])
        ax.plot(x_vals, y_vals, "k-", linewidth=0.8)


def _eval_parametric(t, terms):
    x = np.zeros_like(t, dtype=float)
    for term in terms:
        x += term["amplitude"] * np.cos(term["frequency"] * t + term["phase"])
    return x


def _cubic_bezier(t, p):
    return (1-t)**3*p[0] + 3*(1-t)**2*t*p[1] + 3*(1-t)*t**2*p[2] + t**3*p[3]


def _quad_bezier(t, p):
    return (1-t)**2*p[0] + 2*(1-t)*t*p[1] + t**2*p[2]
