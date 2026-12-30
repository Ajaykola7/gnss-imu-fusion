"""The figure in the README: one run on the real drive, with its two GPS outages.

    python3 scripts/plot.py [--drive FOLDER]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark import DRIVE, GPS, METHODS, OUTAGES, estimate  # noqa: E402
from fusion import kitti, simulate  # noqa: E402

SHOWN = {METHODS[0]: "#9aa0a6", METHODS[3]: "#e8710a", METHODS[5]: "#1a73e8", METHODS[6]: "#188038"}


def main(drive=DRIVE, seed=0):
    record = kitti.read(drive)
    t, truth = record.t, record.position
    fixes = simulate.gps_fixes(t, truth, np.random.default_rng(seed), outages=OUTAGES, **GPS)
    paths = {name: estimate(name, t, record.force, record.turn_rate, fixes, (truth[0], record.velocity[0], record.attitude[0]),
                            np.random.default_rng(seed + 1000))[0] for name in SHOWN}
    figure, (top, side) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    top.plot(*truth[:, :2].T, color="black", lw=3, alpha=0.25, label="Reference (RTK GPS + IMU)")
    gone = np.zeros(len(t), bool)
    for begin, end in OUTAGES:
        gone |= (t >= begin) & (t < end)
    top.plot(*truth[gone, :2].T, ".", color="#d93025", ms=2, label="GPS outages")
    fix = np.array([fixes[k] for k in sorted(fixes)])
    top.plot(fix[:, 0], fix[:, 1], "x", color="#5f6368", ms=4, label="GPS fixes (1 per second)")
    for name, colour in list(SHOWN.items())[1:]:
        top.plot(*paths[name][:, :2].T, color=colour, lw=1.2, label=name)
    top.set_aspect("equal")
    top.set_xlabel("east (m)")
    top.set_ylabel("north (m)")
    top.legend(fontsize=7.5, loc="best")
    top.set_title("KITTI drive 0027, 115 s, 692 m")
    for name, colour in SHOWN.items():
        side.semilogy(t, np.maximum(np.linalg.norm((paths[name] - truth)[:, :2], axis=1), 0.05), color=colour, lw=1.2, label=name)
    for begin, end in OUTAGES:
        side.axvspan(begin, end, color="#d93025", alpha=0.08)
    side.set_xlabel("time (s)")
    side.set_ylabel("horizontal error (m)")
    side.set_title("Error over time (shaded: no GPS)")
    side.legend(fontsize=7.5, loc="upper left")
    side.grid(alpha=0.3, which="both")
    figure.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    figure.savefig(ROOT / "docs/kitti_run.png", dpi=130, metadata={"Software": None})
    print("wrote docs/kitti_run.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", type=pathlib.Path, default=DRIVE)
    main(parser.parse_args().drive)
