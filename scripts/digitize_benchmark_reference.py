"""Digitize the seven published CPU/GPU curves from the cuOSQP PDF.

The calibration applies to the publisher PDF identified in the output metadata.
Requires PyMuPDF; the run-time benchmark itself does not depend on it.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import fitz


# page (zero based), blue/red path index, log-x origin, time=1 ordinate, y decade.
CALIBRATION = {
    "Control": (8, 240, 242, 175.918, 142.474, 15.866),
    "Equality": (8, 658, 660, 175.918, 243.349, 13.908),
    "Huber": (8, 1101, 1103, 175.918, 349.962, 20.6625),
    "Lasso": (8, 1533, 1535, 175.742, 460.253, 18.46725),
    "Portfolio": (9, 240, 242, 165.442, 142.173, 18.9575),
    "Random": (9, 660, 662, 165.442, 247.325, 19.5085),
    "SVM": (9, 1092, 1094, 165.266, 358.325, 18.90375),
}
PDF_SHA256 = "d09f11a67a0a967e364124e4fc9d38a398a79da9d22d2c72caebef94d11b9525"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/seven_benchmarks"))
    args = parser.parse_args()
    if hashlib.sha256(args.paper.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("PDF differs from the calibrated publisher version")
    args.output.mkdir(parents=True, exist_ok=True)
    with fitz.open(args.paper) as document, (args.output / "paper_reference.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "point", "nnz_approx", "qdldl_s_approx", "gpu_s_approx", "figure"])
        for family, (page, cpu_index, gpu_index, x0, y0, step) in CALIBRATION.items():
            drawings = document[page].get_drawings()
            curves = []
            for index in (cpu_index, gpu_index):
                items = drawings[index]["items"]
                assert len(items) == 14 and all(item[0] == "l" for item in items)
                curves.append([items[0][1]] + [item[2] for item in items])
            for i, (cpu, gpu) in enumerate(zip(*curves), 1):
                assert abs(cpu.x-gpu.x) < .01
                nnz = 1e4 * 10**((cpu.x-x0)/29.096)
                writer.writerow([family, i, f"{nnz:.5g}", f"{10**((y0-cpu.y)/step):.5g}",
                                 f"{10**((y0-gpu.y)/step):.5g}", 2 if page == 8 else 3])
    metadata = dict(doi="10.1016/j.jpdc.2020.05.021", pdf_sha256=PDF_SHA256,
                    method="PDF vector paths; log-axis calibration; approximate values",
                    x_decade_pdf_points=29.096, calibration=CALIBRATION)
    (args.output / "reference_calibration.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
