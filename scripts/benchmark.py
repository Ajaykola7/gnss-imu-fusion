"""Every number in the README.

    python3 scripts/benchmark.py kitti          the real drive, 50 runs with different GPS noise
    python3 scripts/benchmark.py simulated      a drive with exact truth: is the filter honest about its errors?

The KITTI drive is read from ../datasets/kitti-raw/2011_09_30/2011_09_30_drive_0027_sync unless --drive says otherwise.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fusion import baselines, eskf, kitti, rotation, simulate  # noqa: E402

DRIVE = ROOT.parent / "datasets/kitti-raw/2011_09_30/2011_09_30_drive_0027_sync"
OUTAGES = ((25.0, 45.0), (65.0, 95.0))                  # seconds without GPS: 20 s, then 30 s
GPS = dict(every=1.0, sigma=(2.0, 2.0, 4.0), correlation_time=30.0)
START_SIGMA = np.array([2.0] * 3 + [0.3] * 3 + [np.radians(0.5), np.radians(0.5), np.radians(3)] + [0.05] * 3 + [0.002] * 3)   # roll, pitch, heading
CHI2_2_95 = 5.991                                       # 95% of a 2-D normal error lies inside this squared distance
METHODS = ("GPS only, last fix", "GPS with a motion model, no IMU", "IMU only, from a known start", "IMU + GPS (error-state Kalman filter)",
           "+ no sliding sideways", "+ GPS error carried as a state", "+ smoother (offline)")
WANDER = eskf.Noise(gps_wander=GPS["correlation_time"])


def start_state(position, velocity, attitude, rng):
    """The truth, moved by a random error of the size the filter is told to expect."""
    d = rng.normal(0, 1, 15) * START_SIGMA
    return eskf.State(position, velocity, attitude).plus(d), np.diag(START_SIGMA ** 2)


def estimate(name, t, force, turn, fixes, truth_start, rng):
    start, P0 = start_state(*truth_start, rng)
    if name == METHODS[0]:
        return baselines.hold_last_fix(t, fixes), None
    if name == METHODS[1]:
        return baselines.constant_velocity(t, fixes, start_velocity=start.velocity), None
    if name == METHODS[2]:
        steps = eskf.run(eskf.State(*truth_start), P0, t, force, turn, {}, sideways=False)
    elif name == METHODS[3]:
        steps = eskf.run(start, P0, t, force, turn, fixes, sideways=False)
    else:
        steps = eskf.run(start, P0, t, force, turn, fixes, noise=WANDER if name in METHODS[5:] else None)
        if name == METHODS[6]:
            steps = eskf.smooth(steps)
    return eskf.positions(steps), steps


def scores(t, truth, estimate_, heading=None):
    horizontal = np.linalg.norm((estimate_ - truth)[:, :2], axis=1)
    out = np.zeros(len(t), bool)
    for begin, end in OUTAGES:
        out |= (t >= begin) & (t < end)
    result = {"rmse": float(np.sqrt(np.mean(horizontal ** 2))), "rmse_with_gps": float(np.sqrt(np.mean(horizontal[~out] ** 2))),
              "worst_in_outage": float(horizontal[out].max()), "end_of_outages": [float(horizontal[np.flatnonzero(t < end)[-1]]) for _, end in OUTAGES]}
    if heading is not None:
        result["heading_deg"] = float(np.degrees(np.sqrt(np.mean(heading ** 2))))
    return result


def heading_error(steps, attitude):
    return np.array([rotation.log(s.state.attitude.T @ R)[2] for s, R in zip(steps, attitude)])


def kitti_runs(runs, drive=DRIVE):
    record = kitti.read(drive)
    t, truth = record.t, record.position
    results = {name: [] for name in METHODS}
    within = {name: [] for name in METHODS[4:]}
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        fixes = simulate.gps_fixes(t, truth, rng, outages=OUTAGES, **GPS)
        for name in METHODS:
            path, steps = estimate(name, t, record.force, record.turn_rate, fixes, (truth[0], record.velocity[0], record.attitude[0]), np.random.default_rng(seed + 1000))
            results[name].append(scores(t, truth, path, heading_error(steps, record.attitude) if steps else None))
            if name in within:
                error = (path - truth)[:, :2]
                distance = [e @ np.linalg.solve(s.covariance[:2, :2], e) for e, s in zip(error, steps)]
                within[name].append(float(np.mean(np.array(distance) < CHI2_2_95)))
    table = summarise(results)
    print("\nShare of moments where the horizontal error was inside the filter's own 95% ellipse (95% is honest):")
    for name, values in within.items():
        print(f"  {name}: {100 * np.mean(values):.0f}%")
    outliers = outlier_runs(record, runs)
    return {"runs": runs, "outages": OUTAGES, "gps": GPS, "table": table, "inside_95_ellipse": {k: float(np.mean(v)) for k, v in within.items()}, "outliers": outliers}


def outlier_runs(record, runs):
    """Three fixes 25 m off: with and without the outlier test."""
    t, truth = record.t, record.position
    out = {}
    for gate in (True, False):
        errors = []
        for seed in range(runs):
            rng = np.random.default_rng(seed)
            fixes = simulate.gps_fixes(t, truth, rng, outliers=((15.0, 25.0), (55.0, 25.0), (105.0, 25.0)), **GPS)
            start, P0 = start_state(truth[0], record.velocity[0], record.attitude[0], np.random.default_rng(seed + 1000))
            path = eskf.positions(eskf.run(start, P0, t, record.force, record.turn_rate, fixes, gate=gate))
            near = np.zeros(len(t), bool)
            for when in (15.0, 55.0, 105.0):
                near |= (t >= when - 0.5) & (t < when + 5)
            errors.append(np.linalg.norm((path - truth)[:, :2], axis=1)[near].max())
        out["with the outlier test" if gate else "without"] = float(np.mean(errors))
    print("Three GPS fixes 25 m off, worst horizontal error in the 5 s after each (mean over runs): " + ", ".join(f"{k} {v:.1f} m" for k, v in out.items()))
    return out


def summarise(results):
    table = {}
    print("| Method | Error, whole drive | With GPS | Worst during outages | After the 20 s outage | After the 30 s outage | Heading |\n|" + "---|" * 7)
    for name, rows in results.items():
        mean = lambda key: float(np.mean([r[key] for r in rows]))                     # noqa: E731
        ends = np.mean([r["end_of_outages"] for r in rows], axis=0)
        table[name] = {"rmse": mean("rmse"), "rmse_with_gps": mean("rmse_with_gps"), "worst_in_outage": mean("worst_in_outage"),
                       "end_of_outages": ends.tolist(), "heading_deg": mean("heading_deg") if "heading_deg" in rows[0] else None}
        heading = f"{table[name]['heading_deg']:.2f}°" if table[name]["heading_deg"] is not None else "-"
        print(f"| {name} | {table[name]['rmse']:.2f} m | {table[name]['rmse_with_gps']:.2f} m | {table[name]['worst_in_outage']:.2f} m | "
              f"{ends[0]:.2f} m | {ends[1]:.2f} m | {heading} |")
    return table


def simulated_runs(runs):
    """Here every error is known, so the filter's own uncertainty can be checked: NEES should average 15 for 15 error states."""
    drive = simulate.drive()
    nees, bias_error, rmse = [], [], []
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        force, turn, ba, bg = simulate.imu_readings(drive, rng)
        fixes = simulate.gps_fixes(drive.t, drive.position, rng, outages=OUTAGES, every=1.0, sigma=(2.0, 2.0, 4.0))
        start, P0 = start_state(drive.position[0], drive.velocity[0], drive.attitude[0], np.random.default_rng(seed + 1000))
        steps = eskf.run(start, P0, drive.t, force, turn, fixes)
        late = range(len(drive.t) // 4, len(drive.t), 20)
        errors = [eskf.State(drive.position[k], drive.velocity[k], drive.attitude[k], ba, bg).minus(steps[k].state) for k in late]
        nees.append(np.mean([e @ np.linalg.solve(steps[k].covariance, e) for e, k in zip(errors, late)]))
        bias_error.append([np.linalg.norm(steps[-1].state.accel_bias - ba) / np.linalg.norm(ba), np.linalg.norm(steps[-1].state.gyro_bias - bg) / np.linalg.norm(bg)])
        rmse.append(np.sqrt(np.mean(np.sum((eskf.positions(steps) - drive.position)[:, :2] ** 2, 1))))
    nees = np.array(nees)
    low, high = np.quantile(nees, [0.05, 0.95])
    print(f"NEES over {runs} simulated drives: mean {nees.mean():.1f} (15 means honest), 90% of runs between {low:.1f} and {high:.1f}")
    print(f"accelerometer bias recovered to {100 * np.median(np.array(bias_error)[:, 0]):.0f}% of its size, gyro bias to {100 * np.median(np.array(bias_error)[:, 1]):.0f}% (medians)")
    print(f"horizontal error {np.mean(rmse):.2f} m")
    return {"runs": runs, "nees_mean": float(nees.mean()), "nees_90": [float(low), float(high)], "bias_error_median": np.median(bias_error, axis=0).tolist(),
            "rmse": float(np.mean(rmse))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("kitti", "simulated"))
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--drive", type=pathlib.Path, default=DRIVE, help="a KITTI raw drive folder (only its oxts folder is read)")
    arguments = parser.parse_args()
    result = kitti_runs(arguments.runs, arguments.drive) if arguments.what == "kitti" else simulated_runs(arguments.runs)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/{arguments.what}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
