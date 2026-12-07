"""Rebuild the IXI archive-cost crossover from the frozen paired pilot."""
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1]
RELEASE = HERE.parent
MIB = 1024**2
KIB = 1024
BLUE = "#28618D"
TEAL = "#007C76"
ORANGE = "#A6542A"
DARK = "#24313A"
GRID = "#DCE3E7"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_paired_data():
    old = read_json(OUTPUTS / "brats-ixi-round3/test-summary.json")["ixi"]["paired"]
    new = read_json(RELEASE / "pilot-summary.json")["ixi"]
    release = read_json(RELEASE / "release.json")
    new_fixed = sum(item["bytes"] for item in release["datasets"]["ixi"]["assets"].values())
    new_fixed += sum(item["bytes"] for item in release["libraries"].values())
    if new_fixed != new["resources"] + new["libraries"]:
        raise ValueError("A6 shared-resource accounting differs from the pilot")

    old_rows = {
        (row["case"], row["mode"]): row
        for row in read_json(OUTPUTS / "brats-ixi-round3/test-volumes.json")
        if row["dataset"] == "ixi"
    }
    by_case = defaultdict(dict)
    with (RELEASE / "pilot-volumes.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset"] != "ixi":
                continue
            case, modality = row["case"], row["modality"]
            baseline = old_rows[case, modality]
            if (row["exact"] != "True" or not baseline["exact"]
                    or row["sha256"] != baseline["source_sha"]
                    or int(row["original_bytes"]) != baseline["bytes"]
                    or modality in by_case[case]):
                raise ValueError(f"Pairing evidence differs for {case}/{modality}")
            by_case[case][modality] = (baseline["bytes"], int(row["bytes"]))

    paired = []
    for case, modalities in sorted(by_case.items()):
        if set(modalities) != {"T2", "PD"}:
            raise ValueError(f"Incomplete T2 and PD for {case}")
        old_bytes, new_bytes = map(sum, zip(*modalities.values()))
        paired.append(dict(subject=case, site=case.split("-")[1],
                           old_payload_bytes=old_bytes, a6_payload_bytes=new_bytes,
                           a6_excess_bytes=new_bytes - old_bytes))
    if (len(paired) != new["cases"] or sum(r["old_payload_bytes"] for r in paired) != new["original_bytes"]
            or sum(r["a6_payload_bytes"] for r in paired) != new["bytes"]):
        raise ValueError("Paired totals differ from the pilot")
    return old["resources"], new_fixed, old["subjects"], paired


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(fixed_saving, mean_delta, cohort_size, paired):
    count = len(paired)
    crossing = fixed_saving / mean_delta
    threshold = fixed_saving / cohort_size / KIB
    n = np.arange(1, cohort_size + 1)
    savings = (fixed_saving - n * float(mean_delta)) / MIB
    observed = savings[count - 1]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 9, "axes.titleweight": "medium", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.65, "axes.edgecolor": DARK,
        "text.color": DARK, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "svg.fonttype": "none",
        "pdf.fonttype": 42, "axes.unicode_minus": True,
    })
    fig, (main, detail) = plt.subplots(
        1, 2, figsize=(7.16, 2.60), gridspec_kw={"width_ratios": [1.55, 1]},
    )
    fig.subplots_adjust(left=.092, right=.965, bottom=.22, top=.86, wspace=.36)

    main.set_title("(a) Archive storage difference", loc="left", pad=8)
    main.axhline(0, color=DARK, lw=.65)
    main.axvline(float(crossing), color=GRID, lw=.85, ls="--")
    main.plot(n, savings, color=BLUE, lw=1.65, ls=(0, (4, 2)), zorder=2,
              label="Pilot-mean projection")
    main.scatter(count, observed, color=TEAL, s=23, zorder=4)
    main.scatter(cohort_size, savings[-1], edgecolors=BLUE, facecolors="white",
                 linewidths=1.05, s=23, zorder=4)
    main.annotate(f"Measured, {count} subjects", (count, observed),
                  xytext=(7, 4), textcoords="offset points", color=TEAL, fontsize=7.0)
    main.annotate(f"Break-even at {float(crossing):.2f}", (float(crossing), 0),
                  xytext=(6, 4), textcoords="offset points", fontsize=7.0)
    main.annotate(f"{abs(savings[-1]):.2f} MiB more with A6", (cohort_size, savings[-1]),
                  xytext=(-6, -6), textcoords="offset points", ha="right", va="top",
                  color=BLUE, fontsize=7.0)
    main.set_xlim(-1, cohort_size + 3)
    main.set_ylim(float(savings[-1]) - .49, .64)
    main.set_xticks([3, 30, 60, 90, cohort_size])
    main.yaxis.set_major_locator(MaxNLocator(5))
    main.set_xlabel("Archived IXI subjects")
    main.set_ylabel("Old − A6 archive size (MiB)")
    main.grid(axis="y", color=GRID, lw=.45, zorder=0)
    main.legend(loc="upper right", frameon=False, fontsize=7.0)

    detail.set_title("(b) Pilot payload differences", loc="left", pad=8)
    detail.axvline(threshold, color=ORANGE, lw=1.05, ls=(0, (2, 2)))
    positions = np.arange(count + 1)
    delta = [r["a6_excess_bytes"] / KIB for r in paired] + [float(mean_delta) / KIB]
    detail.hlines(positions, 0, delta, color=GRID, lw=.9)
    detail.scatter(delta[:-1], positions[:-1], color=TEAL, s=23, zorder=3)
    detail.scatter(delta[-1], positions[-1], color=BLUE, s=24, marker="D", zorder=3)
    detail.set_yticks(positions, [r["site"] for r in paired] + ["Mean"])
    detail.tick_params(axis="y", length=0)
    detail.set_ylim(count + .9, -.55)
    detail.set_xlim(0, max(delta) * 1.117)
    detail.text(threshold + 1.45, count + .65,
                f"{cohort_size}-subject break-even at {threshold:.2f} KiB",
                color=ORANGE, fontsize=7.0, ha="left", va="center")
    detail.set_xlabel("A6 − old payload (KiB per subject)")
    detail.xaxis.set_major_locator(MaxNLocator(6, integer=True))

    for suffix in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"ixi_archive_crossover.{suffix}", dpi=350, facecolor="white")
    plt.close(fig)


def main():
    old_fixed, a6_fixed, cohort_size, paired = load_paired_data()
    fixed_saving = old_fixed - a6_fixed
    count = len(paired)
    mean_delta = Fraction(sum(row["a6_excess_bytes"] for row in paired), count)
    crossing = fixed_saving / mean_delta
    if fixed_saving <= 0 or not 0 < crossing < cohort_size:
        raise ValueError("Expected a positive crossover within the illustrated cohort range")
    projection = []
    for n in range(1, cohort_size + 1):
        gap = fixed_saving - n * mean_delta
        projection.append(dict(subjects=n, old_minus_a6_bytes=float(gap),
                               old_minus_a6_mib=float(gap / MIB),
                               provenance="measured_pilot_total" if n == count else "pilot_mean_projection"))
    write_csv(HERE / "paired_payloads.csv", paired)
    write_csv(HERE / "archive_projection.csv", projection)
    plot(fixed_saving, mean_delta, cohort_size, paired)
    print(f"Break-even = {float(crossing):.6f} subjects, overall mean delta = {float(mean_delta):.6f} B")


if __name__ == "__main__":
    main()
