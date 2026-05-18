from dataclasses import dataclass, field
from typing import Any
import sys


@dataclass
class Equation:
    kind: str       # "parametric" | "implicit" | "explicit" | "hatch"
    label: str
    desmos_str: str
    domain: tuple = (0, 1)
    params: dict = field(default_factory=dict)


EquationSet = list  # list[Equation]


def format_equations_txt(eq_set: EquationSet, path: str = None) -> str:
    sections: dict[str, list[Equation]] = {}
    for eq in eq_set:
        sections.setdefault(eq.kind, []).append(eq)

    lines = []
    for kind, eqs in sections.items():
        lines.append(f"# === {kind.upper()} ({len(eqs)} equations) ===")
        for i, eq in enumerate(eqs, 1):
            lines.append(f"# {eq.label}")
            lines.append(eq.desmos_str)
            lines.append("")

    text = "\n".join(lines)

    if path:
        with open(path, "w") as f:
            f.write(text)
        print(f"Equations saved to {path}", file=sys.stderr)
    else:
        print(text)

    return text


def format_desmos_paste(eq_set: EquationSet) -> str:
    return "\n".join(eq.desmos_str for eq in eq_set)
