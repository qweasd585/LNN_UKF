from __future__ import annotations

from lnn_ukf.experiment import ExperimentConfig, run_experiment


def test_tiny_end_to_end_experiment_writes_auditable_artifacts(tmp_path) -> None:
    config = ExperimentConfig(
        output_dir=str(tmp_path / "results"),
        synthetic_trajectories=12,
        synthetic_steps=12,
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
