"""Inspect sparse AUV CSV fields before defining a localisation data adapter.

Usage: python tools/audit_auv_sparse.py path/to/AUV*_Sparse.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.files:
        data = pd.read_csv(path)
        required = {"Time", "x", "y", "dx", "dy", "Vx", "Vy", "delay"}
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        positions = data[["x", "y"]].to_numpy(dtype=float)
        recorded_deltas = data[["dx", "dy"]].to_numpy(dtype=float)[1:]
        discrepancy = np.max(np.abs(np.diff(positions, axis=0) - recorded_deltas))
        print(f"{path.name}: rows={len(data)}, time intervals={np.unique(np.diff(data['Time']))}")
        print(f"  max absolute difference between dx/dy and position differences: {discrepancy:.3g}")
        print(f"  columns={list(data.columns)}, missing values={int(data.isna().sum().sum())}")


if __name__ == "__main__":
    main()
