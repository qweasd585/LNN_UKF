from __future__ import annotations

import pytest

from lnn_ukf.experiment import ExperimentConfig, run_experiment
from lnn_ukf.data import make_synthetic_underwater_data, save_npz_dataset


def test_missing_real_data_never_falls_back_to_generated_data(tmp_path):
    with pytest.raises(ValueError, match="AUV data is required"):
        run_experiment(ExperimentConfig(output_dir=str(tmp_path / "results")))


def test_tiny_end_to_end_experiment_writes_auditable_artifacts(tmp_path) -> None:
    data_path = save_npz_dataset(make_synthetic_underwater_data(n_trajectories=4, n_steps=12), tmp_path / "fixture.npz")
    config = ExperimentConfig(
        output_dir=str(tmp_path / "results"),
        data_path=str(data_path),
        temporal_trajectory_index=0,
        hidden_dim=4,
        epochs=1,
        ablation_epochs=1,
        batch_size=3,
        run_ablations=False,
        save_models=False,
        filter_q_candidates=(0.01,),
        filter_r_candidates=(0.16,),
    )
    artifacts = run_experiment(config)
    assert artifacts["report"].is_file()
    assert artifacts["metrics"].is_file()
    assert (artifacts["figures"] / "tau_true_displacement_six.png").is_file()
    assert (artifacts["figures"] / "readout_input_spearman_six.png").is_file()
    assert (tmp_path / "results" / "seed_7" / "models" / "training_curves" / "lnn_ukf_training.png").is_file()
    assert (tmp_path / "results" / "seed_7" / "models" / "training_curves" / "lnn_ukf_training.csv").is_file()
    assert (artifacts["figures"] / "trajectory_comparison_six.png").is_file()
    assert (tmp_path / "results" / "tau_true_displacement_by_trajectory.csv").is_file()
    assert (tmp_path / "results" / "readout_input_spearman_by_trajectory.csv").is_file()
    assert (tmp_path / "results" / "readout_heatmap_similarity_combinations.csv").is_file()
