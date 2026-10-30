import argparse
import csv
import math
import re
from pathlib import Path


MACRO_ORDER = (
    "MosekMainTime",
    "MosekMainCILow",
    "MosekMainCIHigh",
    "MosekMainObj",
    "MosekMainViolation",
    "OriginalMainTime",
    "OriginalMainObj",
    "OriginalMainGap",
    "OriginalMainViolation",
    "StructuredMainTime",
    "StructuredMainCILow",
    "StructuredMainCIHigh",
    "StructuredMainObj",
    "StructuredMainGap",
    "StructuredMainViolation",
    "StructuredVsMosekRatio",
    "StructuredVsMosekRatioLow",
    "StructuredVsMosekRatioHigh",
)


def _decimal(value, digits):
    return f"{float(value):.{digits}f}"


def _scientific(value, digits=3):
    parsed = float(value)
    if parsed == 0.0:
        return "0"
    exponent = int(math.floor(math.log10(abs(parsed))))
    coefficient = parsed / (10.0**exponent)
    return f"{coefficient:.{digits}f}\\times10^{{{exponent}}}"


def expected_formal_macros(rows):
    by_method = {row["method"]: row for row in rows}
    mosek = by_method["mosek"]
    original = by_method["original_cuosqp"]
    structured = by_method["structured_cuosqp"]
    return {
        "MosekMainTime": _decimal(mosek["wall_s"], 6),
        "MosekMainCILow": _decimal(mosek["ci95_low"], 6),
        "MosekMainCIHigh": _decimal(mosek["ci95_high"], 6),
        "MosekMainObj": _decimal(mosek["obj"], 10),
        "MosekMainViolation": _scientific(mosek["max_violation"]),
        "OriginalMainTime": _decimal(original["wall_s"], 6),
        "OriginalMainObj": _scientific(original["obj"], digits=9),
        "OriginalMainGap": _scientific(original["obj_gap"]),
        "OriginalMainViolation": _scientific(
            original["max_violation"]
        ),
        "StructuredMainTime": _decimal(structured["wall_s"], 6),
        "StructuredMainCILow": _decimal(
            structured["ci95_low"], 6
        ),
        "StructuredMainCIHigh": _decimal(
            structured["ci95_high"], 6
        ),
        "StructuredMainObj": _decimal(structured["obj"], 10),
        "StructuredMainGap": _scientific(structured["obj_gap"]),
        "StructuredMainViolation": _scientific(
            structured["max_violation"]
        ),
        "StructuredVsMosekRatio": _decimal(
            float(mosek["wall_s"]) / float(structured["wall_s"]),
            2,
        ),
        "StructuredVsMosekRatioLow": _decimal(
            float(mosek["ci95_low"])
            / float(structured["ci95_high"]),
            2,
        ),
        "StructuredVsMosekRatioHigh": _decimal(
            float(mosek["ci95_high"])
            / float(structured["ci95_low"]),
            2,
        ),
    }


def render_formal_macros(macros):
    lines = [
        "% Generated from the verified canonical comparison CSV.",
        "% Run scripts/formal_report_values.py after formal runs.",
    ]
    for name in MACRO_ORDER:
        lines.append(f"\\newcommand{{\\{name}}}{{{macros[name]}}}")
    return "\n".join(lines) + "\n"


MACRO_RE = re.compile(
    r"^\\newcommand\{\\(?P<name>[A-Za-z0-9]+)\}\{(?P<value>.*)\}$"
)


def parse_formal_macros(text):
    macros = {}
    for raw_line in text.splitlines():
        match = MACRO_RE.match(raw_line.strip())
        if match:
            macros[match.group("name")] = match.group("value")
    return macros


def validate_formal_macros(actual, expected):
    errors = []
    for name, value in expected.items():
        observed = actual.get(name)
        if observed != value:
            errors.append(
                f"{name}: expected {value}, got {observed if observed is not None else 'MISSING'}"
            )
    return errors


def load_comparison_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", required=True)
    parser.add_argument(
        "--macros-out",
        default="report/formal_values.tex",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    expected = expected_formal_macros(
        load_comparison_rows(args.comparison)
    )
    output = Path(args.macros_out)
    if args.check:
        actual = parse_formal_macros(output.read_text(encoding="utf-8"))
        errors = validate_formal_macros(actual, expected)
        if errors:
            print("\n".join(errors))
            return 1
        print(f"Formal report macros verified: {output}")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_formal_macros(expected), encoding="utf-8")
    print(f"Updated formal report macros: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
