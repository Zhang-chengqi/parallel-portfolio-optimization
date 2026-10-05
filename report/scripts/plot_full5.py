#!/usr/bin/env python3
"""Plot structured full-five-constraint performance from the current summary."""

import argparse
import csv

import matplotlib
import numpy as np
import matplotlib.pyplot as plt

from _paths import figures_dir, portfolio_results

matplotlib.use("Agg")
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

parser = argparse.ArgumentParser()
parser.add_argument(
    "--allow-partial",
    action="store_true",
    help="plot complete scales even if some scales failed strict gating",
)
args = parser.parse_args()


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


result_dir = portfolio_results()
out_path = figures_dir() / "fig_full5_scaling.pdf"

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

repeat_path = result_dir / "full5_speed_repeat_summary.csv"
if repeat_path.exists():
    rows = sorted(read_rows(repeat_path), key=lambda row: int(float(row["n"])))
    status_field = next(
        (
            field for field in (
                "all_pairs_accuracy_ok",
                "statistically_comparable",
            )
            if rows and field in rows[0]
        ),
        None,
    )
    legacy_rows = status_field is None
    if status_field is not None:
        comparable_rows = [
            row for row in rows
            if str(row[status_field]).lower() in
            ("1", "true", "yes")
        ]
        incomplete = [row for row in rows if row not in comparable_rows]
        if incomplete and not args.allow_partial:
            scales = ", ".join(
                str(row.get("n", "?")) for row in incomplete
            )
            raise SystemExit(
                "[error] incomplete full5 scales: "
                f"{scales}; refusing to generate a report figure"
            )
        rows = comparable_rows
    if not rows:
        raise SystemExit("[skip] no accuracy-qualified full5 rows")
    ns = [int(float(row["n"])) for row in rows]
    mosek = [float(row["MOSEK_s_median"]) for row in rows]
    cuosqp = [float(row["cuOSQP_s_median"]) for row in rows]
    speed_mean = [float(row["speedup_mean"]) for row in rows]
    speed_median = [float(row["speedup_median"]) for row in rows]
    speed_low = [float(row["speedup_ci95_low"]) for row in rows]
    speed_high = [float(row["speedup_ci95_high"]) for row in rows]

    axes[0].loglog(
        ns, mosek, "o-", color="#2b3e50", label="MOSEK median",
        markersize=5,
    )
    axes[0].loglog(
        ns, cuosqp, "s-", color="#d7301f",
        label="structured cuosqp median", markersize=5,
    )
    axes[1].errorbar(
        ns,
        speed_mean,
        yerr=np.vstack([
            np.asarray(speed_mean) - np.asarray(speed_low),
            np.asarray(speed_high) - np.asarray(speed_mean),
        ]),
        fmt="o-",
        color="#d7301f",
        capsize=4,
        markersize=5,
        label="paired mean, 95% CI",
    )
    axes[1].semilogx(
        ns, speed_median, "s--", color="#2b3e50",
        markersize=4, label="paired median",
    )
    axes[1].set_title(
        "Legacy paired full5 timing (old model)"
        if legacy_rows else "Paired repeated full5 timing"
    )
else:
    rows = sorted(
        read_rows(result_dir / "full5_summary.csv"),
        key=lambda row: int(row["n"]),
    )
    ns = [int(row["n"]) for row in rows]
    mosek = [float(row["mosek_s"]) for row in rows]
    cuosqp = [float(row["structured_gpu_s"]) for row in rows]
    ratio = [float(row["structured_vs_mosek_time_ratio"]) for row in rows]
    speedup = [1.0 / value if value > 0 else np.nan for value in ratio]
    axes[0].loglog(
        ns, mosek, "o-", color="#2b3e50", label="MOSEK", markersize=5,
    )
    axes[0].loglog(
        ns, cuosqp, "s-", color="#d7301f",
        label="structured cuosqp", markersize=5,
    )
    axes[1].semilogx(
        ns, speedup, "o-", color="#d7301f", markersize=5,
    )
    axes[1].set_title("Structured cuosqp speedup")

axes[0].set_xlabel("assets $n$")
axes[0].set_ylabel("time (s)")
axes[0].set_title("Full five-constraint problem")
axes[0].grid(True, which="both", ls="--", alpha=0.3)
axes[0].legend()

axes[1].axhline(1.0, color="gray", ls="--", lw=0.8, label="$S=1$")
axes[1].set_xlabel("assets $n$")
axes[1].set_ylabel(
    r"speedup $S=T_{\rm MOSEK}/T_{\rm cuosqp}$"
)
axes[1].grid(True, which="both", ls="--", alpha=0.3)
axes[1].legend()

fig.tight_layout()
fig.savefig(str(out_path), bbox_inches="tight")
plt.close(fig)
print("  fig_full5_scaling.pdf")
