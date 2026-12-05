from __future__ import annotations

import numpy as np
import subprocess
import sys
from pathlib import Path

from lnn_ukf.data import (
    load_npz_dataset,
    make_synthetic_underwater_data,
    save_npz_dataset,
    split_by_trajectory,
)


def test_sparse_adapter_uses_velocity_not_true_displacement(tmp_path):
    source = tmp_path / "auv.csv"
    source.write_text("Time,Vx,Vy,delay,x,y,dx,dy\n0,1,2,5,3,4,0,0\n20,4,5,6,100,200,97,196\n")
    output = tmp_path / "data.npz"
    converter = Path(__file__).resolve().parents[1] / "tools" / "convert_auv_sparse.py"
    subprocess.run([sys.executable, str(converter), str(source), "--output", str(output),
                    "--delay-to-metres", "1", "--velocity-timing", "start"], check=True)
    dataset = load_npz_dataset(output)
    np.testing.assert_allclose(dataset.controls[0, 0], [20, 40])
    np.testing.assert_allclose(dataset.measurements[0, :, 0], [5, 6])
    np.testing.assert_allclose(dataset.beacons, [[0, 0]])


def test_synthetic_data_contract_and_round_trip(tmp_path) -> None:
    data = make_synthetic_underwater_data(n_trajectories=10, n_steps=12, seed=3)
    assert data.controls.shape == (10, 11, 2)
    assert data.measurements.shape[:2] == (10, 12)
    assert data.states.shape == (10, 12, 2)
    assert data.beacons.shape[1] == 2
    target = save_npz_dataset(data, tmp_path / "underwater.npz")
    restored = load_npz_dataset(target)
    assert np.allclose(restored.controls, data.controls)
    assert np.allclose(restored.states, data.states)
    assert np.allclose(restored.measurements, data.measurements, equal_nan=True)


def test_split_is_trajectory_level() -> None:
    data = make_synthetic_underwater_data(n_trajectories=15, n_steps=9, seed=4)
    splits = split_by_trajectory(data, seed=9)
    assert sum(item.n_trajectories for item in splits.values()) == data.n_trajectories
    assert all(item.states.shape[1:] == data.states.shape[1:] for item in splits.values())
