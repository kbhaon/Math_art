#!/usr/bin/env python3
import argparse
import shutil
import sys

import matplotlib
matplotlib.use("Agg")

from math_art.image_utils import load_image, preprocess, extract_contours
from math_art.output.equation_formatter import format_equations_txt, format_desmos_paste
from math_art.output.plotter import render_preview


def pick_strategy(preprocessed: dict, requested: str) -> str:
    if requested != "auto":
        return requested
    contours = extract_contours(preprocessed["edges"], top_k=20)
    if len(contours) <= 5:
        return "geometric"
    if shutil.which("potrace"):
        return "bezier"
    return "fourier"


def run_strategy(name: str, preprocessed: dict, args) -> list:
    if name == "fourier":
        from math_art.strategies import fourier
        return fourier.run(preprocessed, n_terms=args.terms)

    if name == "bezier":
        from math_art.strategies import bezier
        try:
            return bezier.run(preprocessed)
        except RuntimeError as e:
            print(f"[bezier] {e}", file=sys.stderr)
            print("[bezier] Falling back to fourier.", file=sys.stderr)
            from math_art.strategies import fourier
            return fourier.run(preprocessed, n_terms=args.terms)

    if name == "geometric":
        from math_art.strategies import geometric
        return geometric.run(preprocessed)

    if name == "hatch":
        from math_art.strategies import hatching
        return hatching.run(
            preprocessed,
            angle_deg=args.hatch_angle,
            style=args.hatch_style,
            density=args.hatch_density,
        )

    raise ValueError(f"Unknown strategy: {name}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert a PNG image into mathematical equations (Desmos art)."
    )
    parser.add_argument("--image", required=True, help="Input PNG file")
    parser.add_argument(
        "--strategy",
        default="auto",
        choices=["fourier", "bezier", "geometric", "hatch", "auto"],
        help="Equation generation strategy (default: auto)",
    )
    parser.add_argument("--terms", type=int, default=100,
                        help="Fourier term count per contour (default: 100)")
    parser.add_argument("--hatch", action="store_true",
                        help="Add hatching shading layer on top of outline strategy")
    parser.add_argument("--hatch-angle", type=float, default=45.0,
                        help="Hatch line angle in degrees (default: 45)")
    parser.add_argument("--hatch-style", default="single",
                        choices=["single", "cross", "contour"],
                        help="Hatching style (default: single)")
    parser.add_argument("--hatch-density", type=float, default=0.7,
                        help="Hatch density 0.0 (sparse) – 1.0 (dense), default: 0.7")
    parser.add_argument("--output", help="Save equations to this .txt file")
    parser.add_argument("--save-plot", help="Save matplotlib preview to this PNG file")
    parser.add_argument("--no-show", action="store_true",
                        help="Do not display the interactive plot window")
    args = parser.parse_args()

    print(f"Loading {args.image} ...", file=sys.stderr)
    img = load_image(args.image)
    preprocessed = preprocess(img)

    strategy = pick_strategy(preprocessed, args.strategy)
    print(f"Strategy: {strategy}", file=sys.stderr)

    equations = run_strategy(strategy, preprocessed, args)

    if args.hatch and strategy != "hatch":
        from math_art.strategies import hatching
        print(f"Adding hatch shading ({args.hatch_style}, angle={args.hatch_angle}°) ...", file=sys.stderr)
        hatch_eqs = hatching.run(
            preprocessed,
            angle_deg=args.hatch_angle,
            style=args.hatch_style,
            density=args.hatch_density,
        )
        equations = equations + hatch_eqs

    print(f"Generated {len(equations)} equations.", file=sys.stderr)

    # Output equations
    format_equations_txt(equations, path=args.output)

    # Render preview
    show = not args.no_show
    if show:
        matplotlib.use("TkAgg")
        import importlib
        import math_art.output.plotter as plotter_mod
        importlib.reload(plotter_mod)
        plotter_mod.render_preview(equations, preprocessed["original"],
                                   save_path=args.save_plot, show=show)
    else:
        render_preview(equations, preprocessed["original"],
                       save_path=args.save_plot, show=show)


if __name__ == "__main__":
    main()
