"""Convert AUV CSV files to the project's NPZ format with explicit assumptions.

The four CSVs are four complete trajectories; the adapter never uses truth
displacements as model inputs.  Delay conversion and velocity timing must be
specified by the caller rather than guessed from the column names.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delay-to-metres", type=float, required=True,
                        help="Multiply delay values by this known conversion factor")
    parser.add_argument("--velocity-timing", choices=("start", "end"), required=True,
                        help="Use sample at interval start (causal) or end")
    args = parser.parse_args()
    if not np.isfinite(args.delay_to_metres) or args.delay_to_metres <= 0:
        parser.error("--delay-to-metres must be positive and finite")
    states, controls, measurements = [], [], []
    reference_times = None
    for path in args.files:
        frame = pd.read_csv(path)
        columns = ["Time", "Vx", "Vy", "delay", "x", "y"]
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns: {sorted(missing)}")
        values = frame[columns].to_numpy(dtype=float)
        if not np.isfinite(values).all() or len(values) < 2:
            raise ValueError(f"{path}: at least two finite rows are required")
        times = values[:, 0]
        intervals = np.diff(times)
        if np.any(intervals <= 0) or not np.allclose(intervals, intervals[0]):
            raise ValueError(f"{path}: time intervals must be positive and uniform")
        if reference_times is None:
            reference_times = times
        elif not np.array_equal(times, reference_times):
            raise ValueError("all trajectories must use identical time axes")
        velocity = values[:-1, 1:3] if args.velocity_timing == "start" else values[1:, 1:3]
        ranges = values[:, 3] * args.delay_to_metres
        if np.any(ranges < 0):
            raise ValueError(f"{path}: negative converted ranges")
        controls.append(velocity * intervals[:, None])
        measurements.append(ranges[:, None])
        states.append(values[:, 4:6])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, controls=np.stack(controls), measurements=np.stack(measurements),
                        states=np.stack(states), beacons=np.zeros((1, 2)), dt=intervals[0],
                        source_files=np.array([p.name for p in args.files]),
                        delay_to_metres=args.delay_to_metres, velocity_timing=args.velocity_timing)
    print(f"Saved {len(states)} trajectories to {args.output}")


if __name__ == "__main__":
    main()
