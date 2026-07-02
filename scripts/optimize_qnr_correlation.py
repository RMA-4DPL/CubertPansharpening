import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import optuna

def parse_performance_file(results_path: Path):
    content = results_path.expanduser().read_text().splitlines()

    content = filter(lambda line: not (line.startswith("#") or line.startswith("\t") or len(line) == 0), content)
    content = map(lambda line: line.split("\t"), content)
    content = list(content)

    # metrics = content[0]
    values = content[1:]

    # Discard indices
    values = [val[1:] for val in values]
    values = [list(map(float, val)) for val in values]
    values = values[:-1]  # Discard the last line, which is the average

    qnr_vals = [val[0] for val in values]
    dlambda_vals = [val[1] for val in values]
    ds_vals = [val[2] for val in values]
    psnr_pan_vals = [val[3] for val in values]
    psnr_hsi_vals = [val[4] for val in values]
    ssim_vals = [val[5] for val in values]
    sam_vals = [val[6] for val in values]

    return {
        "QNR": np.asarray(qnr_vals),
        "D_lambda": np.asarray(dlambda_vals),
        "D_S": np.asarray(ds_vals),
        "PSNR (PAN)": np.asarray(psnr_pan_vals),
        "PSNR (HSI)": np.asarray(psnr_hsi_vals),
        "SSIM": np.asarray(ssim_vals),
        "SAM": np.asarray(sam_vals)
    }


def _resolve_metric_name(metric_name: str, available: Sequence[str]) -> str:
    aliases = {
        "ssim": ["SSIM", "ssim"],
        "psnr": ["PSNR (PAN)", "PSNR", "PSNR (HSI)", "psnr"],
        "sam": ["SAM", "sam"],
    }
    normalized = metric_name.lower()
    if normalized in aliases:
        for candidate in aliases[normalized]:
            if candidate in available:
                return candidate
    for candidate in available:
        if candidate.lower() == normalized:
            return candidate
    raise KeyError(f"Metric '{metric_name}' is not present in the provided file. Available metrics: {available}")


def load_target_values(performance_path: str | Path, metric_name: str) -> np.ndarray:
    values = []
    available_names = []
    parsed = parse_performance_file(performance_path)
    available_names.extend(parsed.keys())
    resolved_name = _resolve_metric_name(metric_name, parsed.keys())
    values.append(parsed[resolved_name])

    if not values:
        raise ValueError("No performance files were provided")
    return np.concatenate(values)


def load_qnr_sums(sums_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(sums_path).expanduser()
    data = np.load(path, allow_pickle=True)
    spectral_sums = data.item()["spectral_sums"]
    spatial_sums = data.item()["spatial_sums"]
    return spectral_sums, spatial_sums


def compute_qnr_from_sums(
    spectral_sums: np.ndarray,
    spatial_sums: np.ndarray,
    p: float,
    q: float,
    alpha: float,
    beta: float,
    eps: float = 1e-10,
) -> np.ndarray:
    def _distortion(values: np.ndarray, order: float) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.ndim == 1:
            return np.power(np.clip(values / (1.0 + eps), 0.0, None), 1.0 / order)
        if values.ndim >= 2:
            term_count = values.shape[-1]
            summed = np.sum(np.power(np.abs(values), order), axis=-1)
            return np.power(np.clip(summed / (term_count + eps), 0.0, None), 1.0 / order)
        raise ValueError(f"Unsupported sums array shape: {values.shape}")

    d_lambda = _distortion(spectral_sums, p)
    d_s = _distortion(spatial_sums, q)
    qnr = np.power(np.clip(1.0 - d_lambda, 0.0, None), alpha) * np.power(np.clip(1.0 - d_s, 0.0, None), beta)
    return qnr


def r_squared(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size:
        raise ValueError("Input arrays must have the same length")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    corr = np.corrcoef(x, y)[0, 1]
    if not np.isfinite(corr):
        return 0.0
    return float(corr * corr)


def optimize_metric(
    spectral_sums: np.ndarray,
    spatial_sums: np.ndarray,
    target_values: np.ndarray,
    *,
    n_trials: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    def objective(trial: optuna.Trial) -> float:
        p = trial.suggest_float("p", 0.01, 6.0)
        q = trial.suggest_float("q", 0.01, 6.0)
        alpha = trial.suggest_float("alpha", 0.01, 6.0)
        beta = trial.suggest_float("beta", 0.01, 6.0)
        qnr = compute_qnr_from_sums(
            spectral_sums=spectral_sums,
            spatial_sums=spatial_sums,
            p=p,
            q=q,
            alpha=alpha,
            beta=beta,
        )
        return r_squared(qnr, target_values)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    return {
        "p": float(best.params["p"]),
        "q": float(best.params["q"]),
        "alpha": float(best.params["alpha"]),
        "beta": float(best.params["beta"]),
        "r2": float(best.value),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize QNR correlation against image-quality metrics")
    parser.add_argument("--sums_path", type=str, required=True, help="Path to the .npz file containing spectral_sums and spatial_sums")
    parser.add_argument("--performance_path", type=str, required=True, help="Path to the .txt file containing the metric evaluations")
    parser.add_argument("--metric", type=str, default="all", choices=["all", "ssim", "psnr", "sam"], help="Which metric to optimize against")
    parser.add_argument("--n_trials", type=int, default=200, help="Number of Optuna trials")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    spectral_sums, spatial_sums = load_qnr_sums(args.sums_path)
    metric_names = ["ssim", "psnr", "sam"] if args.metric == "all" else [args.metric]

    for metric_name in metric_names:
        target_values = load_target_values(Path(args.performance_path), metric_name)
        if spectral_sums.shape[0] != target_values.shape[0]:
            if spectral_sums.shape[0] == target_values.size:
                target_values = target_values.reshape(-1)
            if spectral_sums.shape[0] != target_values.shape[0]:
                raise ValueError(
                    f"Sample count mismatch: {spectral_sums.shape[0]} QNR samples vs {target_values.shape[0]} metric samples"
                )

        best = optimize_metric(spectral_sums, spatial_sums, target_values, n_trials=args.n_trials, seed=args.seed)
        print(f"Metric: {metric_name.upper()}")
        print(f"  best p={best['p']:.6f} q={best['q']:.6f} alpha={best['alpha']:.6f} beta={best['beta']:.6f}")
        print(f"  best R²={best['r2']:.6f}")


if __name__ == "__main__":
    main()
