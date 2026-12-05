"""End-to-end benchmark, ablation, and interpretability experiment runner.

The runner uses the same trajectory-level split for every model.  It produces
numerical tables and figures from saved arrays; it does not manufacture claims
about an unavailable real data set.  With no ``--data`` argument it creates a
clearly labelled synthetic underwater benchmark so the full implementation can
be executed and audited immediately.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import torch

from .analysis import (
    consistency_summary,
    nees,
    per_trajectory_metrics,
    plot_covariance_calibration,
    plot_metrics_table,
    plot_noise_adaptation,
    plot_readout_input_spearman_grid,
    plot_tau_true_displacement_grid,
    plot_trajectory_comparison,
    plot_trajectory_comparison_grid,
    readout_heatmap_combination_similarity,
    trajectory_metrics,
    readout_input_spearman_correlation,
    vector_feature_spearman_correlation,
    tau_true_displacement_comparison,
)
from .data import TrajectoryData, load_npz_dataset, make_synthetic_underwater_data, save_npz_dataset, split_by_trajectory
from .filters import FilterResult, run_classical_filter
from .lnn_ukf import LNNUKF, LNNUKFConfig
from .networks import RecurrentModelConfig, RecurrentPositionRegressor, count_trainable_parameters
from .training import (
    TrainingConfig,
    TrainingHistory,
    predict_direct,
    predict_lnn_ukf,
    set_reproducible_seed,
    train_direct_model,
    train_lnn_ukf,
)
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class ExperimentConfig:
    """All choices that affect an experimental result."""

    output_dir: str = "results"
    data_path: str | None = None
    seeds: tuple[int, ...] = (7,)
    data_seed: int = 101
    test_trajectory_index: int | None = None
    temporal_trajectory_index: int | None = None
    train_fraction: float = 0.60
    validation_fraction: float = 0.20
    train_all_epochs: bool = False
    synthetic_trajectories: int = 72
    synthetic_steps: int = 72
    hidden_dim: int = 8
    epochs: int = 24
    ablation_epochs: int = 14
    batch_size: int = 12
    learning_rate: float = 2.0e-3
    device: str = "cpu"
    run_ablations: bool = True
    save_models: bool = True
    filter_q_candidates: tuple[float, ...] = (0.0025, 0.01, 0.025, 0.05, 0.10)
    filter_r_candidates: tuple[float, ...] = (0.04, 0.09, 0.16, 0.25, 0.49)

    @classmethod
    def fast(cls, output_dir: str = "results") -> "ExperimentConfig":
        """Return a short smoke/illustration configuration for CPU execution."""
        return cls(
            output_dir=output_dir,
            synthetic_trajectories=30,
            synthetic_steps=40,
            hidden_dim=4,
            epochs=5,
            ablation_epochs=3,
            batch_size=6,
            run_ablations=True,
        )


@dataclass
class SeedRun:
    """In-memory outputs needed to aggregate one random-seed run."""

    metrics: pd.DataFrame
    ablation_metrics: pd.DataFrame
    calibration: pd.DataFrame
    filter_tuning: pd.DataFrame
    full_model: LNNUKF
    full_prediction: dict[str, np.ndarray]
    test_data: TrajectoryData
    main_predictions: dict[str, np.ndarray]
    parameter_counts: dict[str, int]


def _source_data(config: ExperimentConfig) -> tuple[TrajectoryData, str]:
    if config.data_path is not None:
        return load_npz_dataset(config.data_path), f"NPZ data: {Path(config.data_path).resolve()}"
    data = make_synthetic_underwater_data(
        n_trajectories=config.synthetic_trajectories,
        n_steps=config.synthetic_steps,
        seed=config.data_seed,
    )
    return data, "synthetic 2-D underwater range-localisation benchmark"


def _filter_mean_rmse(kind: str, data: TrajectoryData, q: float, r: float) -> float:
    errors: list[float] = []
    for index in range(data.n_trajectories):
        result = run_classical_filter(
            kind,
            data.controls[index],
            data.measurements[index],
            data.beacons,
            data.states[index, 0],
            q_scale=q,
            r_scale=r,
        )
        errors.append(trajectory_metrics(result.states, data.states[index])["rmse"])
    return float(np.nanmean(errors))


def tune_classical_filters(data: TrajectoryData, config: ExperimentConfig) -> tuple[dict[str, tuple[float, float]], pd.DataFrame]:
    """Tune fixed Q/R only on the validation trajectories."""
    selected: dict[str, tuple[float, float]] = {}
    rows: list[dict[str, float | str]] = []
    for kind in ("ekf", "ukf", "ckf"):
        best: tuple[float, float, float] | None = None
        for q in config.filter_q_candidates:
            for r in config.filter_r_candidates:
                rmse = _filter_mean_rmse(kind, data, q, r)
                rows.append({"filter": kind.upper(), "q_variance": q, "r_variance": r, "validation_rmse": rmse})
                if best is None or rmse < best[0]:
                    best = (rmse, q, r)
        assert best is not None
        selected[kind] = (best[1], best[2])
    return selected, pd.DataFrame(rows)


def _run_classical_predictions(
    data: TrajectoryData, choices: Mapping[str, tuple[float, float]]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    predictions: dict[str, np.ndarray] = {}
    covariances: dict[str, np.ndarray] = {}
    innovations: dict[str, np.ndarray] = {}
    nis_values: dict[str, np.ndarray] = {}
    for kind, display_name in (("ekf", "EKF"), ("ukf", "UKF"), ("ckf", "CKF")):
        q, r = choices[kind]
        results: list[FilterResult] = [
            run_classical_filter(
                kind,
                data.controls[index],
                data.measurements[index],
                data.beacons,
                data.states[index, 0],
                q_scale=q,
                r_scale=r,
            )
            for index in range(data.n_trajectories)
        ]
        predictions[display_name] = np.stack([result.states for result in results])
        covariances[display_name] = np.stack([result.covariances for result in results])
        innovations[display_name] = np.stack([result.innovations for result in results])
        nis_values[display_name] = np.stack([result.nis for result in results])
    return predictions, covariances, innovations, nis_values


def _training_config(config: ExperimentConfig, epochs: int) -> TrainingConfig:
    return TrainingConfig(
        epochs=epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        patience=epochs + 1 if config.train_all_epochs else max(3, min(8, epochs // 2)),
        device=config.device,
    )


def _progress_callback(directory: Path, model_name: str, composite_loss: bool):
    """Update per-epoch data and periodically render the training curves."""
    directory.mkdir(parents=True, exist_ok=True)

    def record(history: TrainingHistory, final: bool) -> None:
        epoch = len(history.train_loss)
        data = pd.DataFrame({"epoch": np.arange(1, epoch + 1),
                             "train_loss": history.train_loss,
                             "validation_position_mse": history.validation_loss})
        data.to_csv(directory / (model_name + "_training.csv"), index=False)
        if not final and epoch != 1 and epoch % 5:
            return
        figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        label = "Training objective (MSE + NLL + covariance)" if composite_loss else "Training position MSE"
        axis.plot(data["epoch"], data["train_loss"], label=label, color="tab:blue")
        axis.plot(data["epoch"], data["validation_position_mse"], label="Validation position MSE", color="tab:orange")
        if final and history.best_epoch >= 0:
            axis.axvline(history.best_epoch + 1, color="grey", linestyle="--", label="Best validation epoch")
        axis.set(xlabel="Epoch", ylabel="Loss", title=model_name + " training history")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        figure.savefig(directory / (model_name + "_training.png"), dpi=150)
        plt.close(figure)

    return record


def _direct_models(
    train_data: TrajectoryData,
    validation_data: TrajectoryData,
    test_data: TrajectoryData,
    config: ExperimentConfig,
    model_directory: Path,
) -> tuple[dict[str, np.ndarray], dict[str, int], dict[str, dict[str, list[float] | int]]]:
    predictions: dict[str, np.ndarray] = {}
    parameters: dict[str, int] = {}
    histories: dict[str, dict[str, list[float] | int]] = {}
    cell_input_dim = train_data.controls.shape[-1] + train_data.states.shape[-1]
    for kind, display_name in (("lnn", "LNN"), ("lstm", "LSTM"), ("ctgru", "CTGRU"), ("ctrnn", "CTRNN")):
        model = RecurrentPositionRegressor(
            kind, RecurrentModelConfig(input_dim=cell_input_dim, hidden_dim=config.hidden_dim)
        )
        history = train_direct_model(model, train_data, validation_data, _training_config(config, config.epochs),
                                     _progress_callback(model_directory / "training_curves", display_name.lower(), False))
        predictions[display_name] = predict_direct(model, test_data, config.device)["positions"]
        parameters[display_name] = count_trainable_parameters(model)
        histories[display_name] = {
            "train_loss": history.train_loss,
            "validation_loss": history.validation_loss,
            "best_epoch": history.best_epoch,
        }
        if config.save_models:
            model_directory.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_directory / f"{display_name.lower()}.pt")
            (model_directory / f"{display_name.lower()}_history.json").write_text(
                json.dumps(histories[display_name], indent=2), encoding="utf-8")
    return predictions, parameters, histories


def _full_lnn_ukf(
    train_data: TrajectoryData,
    validation_data: TrajectoryData,
    test_data: TrajectoryData,
    config: ExperimentConfig,
    model_directory: Path,
    model_config: LNNUKFConfig | None = None,
    epochs: int | None = None,
) -> tuple[LNNUKF, dict[str, np.ndarray], dict[str, list[float] | int]]:
    input_dim = train_data.controls.shape[-1] + train_data.states.shape[-1]
    resolved_config = model_config or LNNUKFConfig(
        input_dim=input_dim,
        hidden_dim=config.hidden_dim,
        innovation_window=8,
    )
    model = LNNUKF(torch.as_tensor(train_data.beacons, dtype=torch.float32), resolved_config)
    history = train_lnn_ukf(model, train_data, validation_data, _training_config(config, epochs or config.epochs),
                            _progress_callback(model_directory / "training_curves", "lnn_ukf", True))
    prediction = predict_lnn_ukf(model, test_data, config.device)
    history_dict: dict[str, list[float] | int] = {
        "train_loss": history.train_loss,
        "validation_loss": history.validation_loss,
        "best_epoch": history.best_epoch,
    }
    if config.save_models:
        model_directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": model.state_dict(), "model_config": asdict(resolved_config)},
            model_directory / "lnn_ukf.pt",
        )
        (model_directory / "lnn_ukf_history.json").write_text(json.dumps(history_dict, indent=2), encoding="utf-8")
    return model, prediction, history_dict


def _ablation_variants(base: LNNUKFConfig) -> list[tuple[str, LNNUKFConfig]]:
    """Return documented ablations that retain the same data protocol."""
    return [
        ("Fixed Q/R", replace(base, adaptive_process_noise=False, adaptive_measurement_noise=False)),
        ("No covariance feedback", replace(base, covariance_feedback=False)),
        ("Fixed tau", replace(base, liquid=False)),
        ("Unconstrained readout", replace(base, orthogonal_readout=False)),
    ]


def _run_ablations(
    full_prediction: dict[str, np.ndarray],
    base_config: LNNUKFConfig,
    train_data: TrajectoryData,
    validation_data: TrajectoryData,
    test_data: TrajectoryData,
    config: ExperimentConfig,
    model_directory: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    outputs: dict[str, np.ndarray] = {"Full LNN+UKF": full_prediction["positions"]}
    if config.run_ablations:
        for label, variant in _ablation_variants(base_config):
            model, prediction, _ = _full_lnn_ukf(
                train_data,
                validation_data,
                test_data,
                config,
                model_directory / "ablations" / label.replace(" ", "_"),
                model_config=variant,
                epochs=config.ablation_epochs,
            )
            del model
            outputs[label] = prediction["positions"]
    metrics = per_trajectory_metrics(outputs, test_data.states)
    return metrics, outputs


def _bootstrap_summary(metrics: pd.DataFrame, seed: int = 0, draws: int = 2000) -> pd.DataFrame:
    """Aggregate per-trajectory results with non-parametric 95% mean CIs."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    for model, group in metrics.groupby("model", sort=False):
        for metric in ("rmse", "mae", "ade", "fde"):
            values = group[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if len(values) == 0:
                lower = upper = mean = np.nan
            else:
                mean = float(values.mean())
                samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
                lower, upper = np.quantile(samples, [0.025, 0.975])
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "n_trajectory_runs": int(len(values)),
                    "mean": mean,
                    "ci95_low": float(lower),
                    "ci95_high": float(upper),
                }
            )
    return pd.DataFrame(rows)


def _readout_input_features(
    prediction: Mapping[str, np.ndarray],
    test_data: TrajectoryData,
    position_scale: float,
) -> tuple[np.ndarray, list[str]]:
    """Build causal LNN inputs plus interpretable kinematic descriptors.

    The liquid cell directly receives control east/north increments and the
    previous filtered position.  Speed and continuous heading are deterministic
    descriptors of those controls, included so the resulting correlation matrix
    covers the navigation quantities used in scientific interpretation.
    """
    controls = test_data.controls
    heading = np.unwrap(np.arctan2(controls[..., 1], controls[..., 0]), axis=1)
    speed = np.linalg.norm(controls, axis=-1) / test_data.dt
    previous_position = prediction["positions"][:, :-1] / position_scale
    features = np.concatenate(
        (
            controls,
            speed[..., None],
            heading[..., None],
            previous_position,
        ),
        axis=-1,
    )
    names = [
        "control_east_m",
        "control_north_m",
        "speed_m_per_s",
        "heading_rad",
        "filtered_east_scaled",
        "filtered_north_scaled",
    ]
    return features, names


def _interpretability_outputs(
    model: LNNUKF,
    prediction: Mapping[str, np.ndarray],
    test_data: TrajectoryData,
    output_directory: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """Record the requested tau/true-motion and readout diagnostics."""
    output_directory.mkdir(parents=True, exist_ok=True)
    tau = prediction["tau"]
    readout_inputs, input_names = _readout_input_features(
        prediction,
        test_data,
        position_scale=model.config.position_scale,
    )
    selected_count = min(6, tau.shape[0])
    selected_indices = np.linspace(0, tau.shape[0] - 1, selected_count, dtype=int)
    selected_trajectories = pd.DataFrame(
        {
            "trajectory_slot": np.arange(1, selected_count + 1),
            "trajectory_index": selected_indices,
        }
    )
    tau_true_displacement = tau_true_displacement_comparison(
        tau[selected_indices], test_data.states[selected_indices]
    )
    tau_true_displacement["trajectory_index"] = tau_true_displacement["trajectory_index"].map(
        dict(enumerate(selected_indices))
    ).astype(int)

    process_trace = np.trace(prediction["process_covariances"], axis1=-2, axis2=-1)
    measurement_trace = np.trace(prediction["measurement_covariances"][:, 1:], axis1=-2, axis2=-1)
    innovation_norm = np.linalg.norm(np.nan_to_num(prediction["innovations"][:, 1:], nan=0.0), axis=-1)
    noise_correlation = vector_feature_spearman_correlation(
        np.stack((process_trace, measurement_trace), axis=-1),
        innovation_norm[..., None],
        feature_names=["innovation_norm"],
        vector_names=["trace_Q", "trace_R"],
    ).rename(columns={"vector_component": "quantity"})

    # Exact readout closure: sum_i A[:,i] h_i + b equals the affine residual.
    hidden = prediction["hidden"][:, 1:]
    weight = model.readout.weight().detach().cpu().numpy()
    bias = model.readout.bias.detach().cpu().numpy()
    contribution_sum = np.einsum("bth,dh->btd", hidden, weight) + bias
    model_device = next(model.parameters()).device
    with torch.no_grad():
        residual_from_module = model.readout(
            torch.as_tensor(hidden, dtype=torch.float32, device=model_device)
        ).cpu().numpy()
    closure_error = float(np.max(np.abs(contribution_sum - residual_from_module)))
    contributions = hidden[..., :, None] * weight.T[None, None, :, :]

    hidden_covariance = prediction["hidden_covariances"]
    projected_covariance = np.matmul(np.matmul(weight[None, None, :, :], hidden_covariance), weight.T[None, None, :, :])
    position_covariance = prediction["position_covariances"]
    numerator = np.linalg.norm(projected_covariance - position_covariance, axis=(-2, -1))
    denominator = np.maximum(np.linalg.norm(position_covariance, axis=(-2, -1)), 1.0e-12)
    covariance_projection_error = float(np.mean(numerator / denominator))
    smallest_eigenvalue = float(np.min(np.linalg.eigvalsh(position_covariance)))

    plot_tau_true_displacement_grid(
        tau_true_displacement,
        output_directory / "tau_true_displacement_six.png",
    )
    readout_input_correlation = readout_input_spearman_correlation(
        contributions[selected_indices],
        readout_inputs[selected_indices],
        feature_names=input_names,
    )
    readout_input_correlation["trajectory_index"] = readout_input_correlation["trajectory_index"].map(
        dict(enumerate(selected_indices))
    ).astype(int)
    plot_readout_input_spearman_grid(
        readout_input_correlation,
        output_directory / "readout_input_spearman_six.png",
    )
    heatmap_similarity = (readout_heatmap_combination_similarity(readout_input_correlation)
                          if selected_count >= 2 else pd.DataFrame())
    plot_noise_adaptation(
        prediction["process_covariances"],
        prediction["measurement_covariances"],
        prediction["innovations"],
        output_directory / "adaptive_noise_diagnostics.png",
    )
    diagnostics = {
        "readout_closure_max_abs_error": closure_error,
        "mean_covariance_projection_relative_error": covariance_projection_error,
        "minimum_position_covariance_eigenvalue": smallest_eigenvalue,
        "orthogonality_frobenius_error": float(prediction["orthogonality_error"]),
    }
    tables = {
        "tau_true_displacement": tau_true_displacement,
        "selected_trajectories": selected_trajectories,
        "readout_input_correlation": readout_input_correlation,
        "heatmap_similarity": heatmap_similarity,
        "noise_correlation": noise_correlation,
    }
    return tables, diagnostics


def _run_single_seed(
    source_data: TrajectoryData,
    config: ExperimentConfig,
    seed: int,
    output_directory: Path,
) -> SeedRun:
    set_reproducible_seed(seed)
    if config.temporal_trajectory_index is not None:
        index = config.temporal_trajectory_index
        if not 0 <= index < source_data.n_trajectories:
            raise ValueError("temporal trajectory index is out of range")
        n = source_data.n_steps
        train_end = int(n * config.train_fraction)
        val_end = train_end + int(n * config.validation_fraction)
        if min(train_end, val_end - train_end, n - val_end) < 2:
            raise ValueError("temporal split must contain at least two observations per segment")
        def segment(start: int, end: int) -> TrajectoryData:
            return TrajectoryData(controls=source_data.controls[index:index+1, start:end-1],
                                  measurements=source_data.measurements[index:index+1, start:end],
                                  states=source_data.states[index:index+1, start:end],
                                  beacons=source_data.beacons, dt=source_data.dt)
        splits = {"train": segment(0, train_end), "validation": segment(train_end, val_end),
                  "test": segment(val_end, n)}
    elif config.test_trajectory_index is None:
        splits = split_by_trajectory(source_data, seed=config.data_seed)
    else:
        test_index = config.test_trajectory_index
        if source_data.n_trajectories != 4 or test_index not in range(4):
            raise ValueError("leave-one-out requires four trajectories and test index 0..3")
        validation_index = (test_index + 1) % 4
        train_indices = [i for i in range(4) if i not in (test_index, validation_index)]
        splits = {"train": source_data.take(train_indices),
                  "validation": source_data.take([validation_index]),
                  "test": source_data.take([test_index])}
    train_data, validation_data, test_data = splits["train"], splits["validation"], splits["test"]
    seed_directory = output_directory / f"seed_{seed}"
    model_directory = seed_directory / "models"
    choices, filter_tuning = tune_classical_filters(validation_data, config)
    filter_predictions, filter_covariances, filter_innovations, filter_nis = _run_classical_predictions(test_data, choices)

    direct_predictions, direct_parameter_counts, _ = _direct_models(
        train_data, validation_data, test_data, config, model_directory
    )
    base_config = LNNUKFConfig(
        input_dim=train_data.controls.shape[-1] + train_data.states.shape[-1],
        hidden_dim=config.hidden_dim,
        innovation_window=8,
        orthogonal_readout=True,
    )
    full_model, full_prediction, _ = _full_lnn_ukf(
        train_data, validation_data, test_data, config, model_directory, model_config=base_config
    )
    main_predictions = {**filter_predictions, **direct_predictions, "LNN+UKF": full_prediction["positions"]}
    metrics = per_trajectory_metrics(main_predictions, test_data.states)
    metrics.insert(0, "seed", seed)
    parameter_counts = {"EKF": 0, "UKF": 0, "CKF": 0, **direct_parameter_counts, "LNN+UKF": count_trainable_parameters(full_model)}
    metrics["parameters"] = metrics["model"].map(parameter_counts).astype(int)

    ablation_metrics, _ = _run_ablations(
        full_prediction, base_config, train_data, validation_data, test_data, config, model_directory
    )
    ablation_metrics.insert(0, "seed", seed)

    calibration_rows: list[dict[str, float | str | int]] = []
    for name in ("EKF", "UKF", "CKF"):
        summary = consistency_summary(
            filter_predictions[name] - test_data.states,
            filter_covariances[name],
        )
        summary.update({"model": name, "seed": seed})
        calibration_rows.append(summary)
    full_summary = consistency_summary(
        full_prediction["positions"] - test_data.states,
        full_prediction["position_covariances"],
    )
    full_summary.update({"model": "LNN+UKF", "seed": seed})
    calibration_rows.append(full_summary)
    calibration = pd.DataFrame(calibration_rows)

    # Only the first seed creates the detailed plots; all seeds contribute to
    # numerical tables and confidence intervals.
    if seed == config.seeds[0]:
        figures = output_directory / "figures"
        plot_trajectory_comparison(test_data.states, main_predictions, figures / "trajectory_comparison.png", test_data.beacons)
        plot_trajectory_comparison_grid(
            test_data.states,
            main_predictions,
            figures / "trajectory_comparison_six.png",
        )
        plot_metrics_table(metrics, figures / "metrics_comparison.png")
        full_nees = nees(full_prediction["positions"] - test_data.states, full_prediction["position_covariances"])
        plot_covariance_calibration(
            full_nees,
            full_prediction["nis"],
            figures / "lnn_ukf_calibration.png",
            state_dimension=2,
            measurement_dimension=test_data.measurement_dim,
            title="LNN+UKF uncertainty calibration",
        )
        interpretability_tables, diagnostics = _interpretability_outputs(
            full_model,
            full_prediction,
            test_data,
            figures,
        )
        output_tables = {
            "tau_true_displacement_by_trajectory.csv": "tau_true_displacement",
            "selected_interpretability_trajectories.csv": "selected_trajectories",
            "readout_input_spearman_by_trajectory.csv": "readout_input_correlation",
            "readout_heatmap_similarity_combinations.csv": "heatmap_similarity",
            "noise_adaptation_correlation.csv": "noise_correlation",
        }
        for filename, table_name in output_tables.items():
            interpretability_tables[table_name].to_csv(output_directory / filename, index=False)
        (output_directory / "interpretability_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    filter_tuning.insert(0, "seed", seed)
    return SeedRun(
        metrics=metrics,
        ablation_metrics=ablation_metrics,
        calibration=calibration,
        filter_tuning=filter_tuning,
        full_model=full_model,
        full_prediction=full_prediction,
        test_data=test_data,
        main_predictions=main_predictions,
        parameter_counts=parameter_counts,
    )


def _write_report(
    path: Path,
    source_description: str,
    config: ExperimentConfig,
    summary: pd.DataFrame,
    ablation_summary: pd.DataFrame,
) -> None:
    """Write a concise provenance-first report for the generated artifacts."""
    def markdown_table(frame: pd.DataFrame) -> str:
        """Render a small frame without Pandas' optional ``tabulate`` package."""
        table = frame.reset_index()
        columns = [str(column) for column in table.columns]
        lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        for row in table.itertuples(index=False, name=None):
            formatted = [f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value) for value in row]
            lines.append("| " + " | ".join(formatted) + " |")
        return "\n".join(lines)

    summary_table = markdown_table(summary.pivot(index="model", columns="metric", values="mean").round(4))
    ablation_table = markdown_table(ablation_summary.pivot(index="model", columns="metric", values="mean").round(4))
    split_description = ("Each AUV is split chronologically into 60% train, 20% validation, and 20% test; "
                         "each segment starts from its own true initial position."
                         if config.temporal_trajectory_index is not None else
                         "Split by complete trajectory, using training trajectories for learned weights "
                         "and validation trajectories for classical-filter Q/R tuning.")
    text = f"""# LNN+UKF experiment report

Data source: **{source_description}**.

The figures and tables in this directory are computed from the arrays produced
by this run.  If the source is synthetic, they validate code paths and the
experimental protocol only; they must not be reported as AUV field-data
results.  A real run requires an NPZ file with `controls`, `measurements`,
`states`, `beacons`, and optional `dt`, created from the user's LNN_Lack data
through a documented preprocessing step.

## Main comparison

{summary_table}

## Ablation comparison

{ablation_table}

## Protocol

- {split_description}
- All classical filters receive the same initial position, odometry controls,
  beacon geometry, and acoustic ranges.  Direct LNN/LSTM/CTGRU/CTRNN models
  receive the same odometry and initial position in the open-loop task.
- LNN+UKF uses hidden-state sigma points, causal innovation-history Q/R LSTMs,
  nonlinear range updates, and hidden covariance feedback via cross-covariance.
- `tau_true_displacement_by_trajectory.csv` and
  `figures/tau_true_displacement_six.png` compare the raw liquid-time-constant
  vector norm against the raw norm of each true consecutive displacement.  The
  displacement is calculated from reference positions only; acoustic ranges do
  not enter this diagnostic.

Configuration:

```json
{json.dumps(asdict(config), indent=2)}
```
"""
    path.write_text(text, encoding="utf-8")


def run_experiment(config: ExperimentConfig) -> dict[str, Path]:
    """Run full comparison, ablations, calibration, and interpretation output."""
    if not config.seeds:
        raise ValueError("at least one random seed is required")
    output_directory = Path(config.output_dir).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    source_data, source_description = _source_data(config)
    if config.data_path is None:
        save_npz_dataset(source_data, output_directory / "synthetic_dataset.npz")

    runs = [_run_single_seed(source_data, config, seed, output_directory) for seed in config.seeds]
    metrics = pd.concat([run.metrics for run in runs], ignore_index=True)
    ablation_metrics = pd.concat([run.ablation_metrics for run in runs], ignore_index=True)
    calibration = pd.concat([run.calibration for run in runs], ignore_index=True)
    filter_tuning = pd.concat([run.filter_tuning for run in runs], ignore_index=True)
    summary = _bootstrap_summary(metrics, seed=config.data_seed)
    ablation_summary = _bootstrap_summary(ablation_metrics, seed=config.data_seed + 1)

    metrics.to_csv(output_directory / "metrics_per_trajectory.csv", index=False)
    summary.to_csv(output_directory / "metrics_summary.csv", index=False)
    ablation_metrics.to_csv(output_directory / "ablation_metrics_per_trajectory.csv", index=False)
    ablation_summary.to_csv(output_directory / "ablation_metrics_summary.csv", index=False)
    calibration.to_csv(output_directory / "calibration_summary.csv", index=False)
    filter_tuning.to_csv(output_directory / "classical_filter_validation_tuning.csv", index=False)
    (output_directory / "run_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    _write_report(output_directory / "REPORT.md", source_description, config, summary, ablation_summary)
    return {
        "output_dir": output_directory,
        "report": output_directory / "REPORT.md",
        "metrics": output_directory / "metrics_summary.csv",
        "ablations": output_directory / "ablation_metrics_summary.csv",
        "figures": output_directory / "figures",
    }


__all__ = ["ExperimentConfig", "run_experiment", "tune_classical_filters"]
