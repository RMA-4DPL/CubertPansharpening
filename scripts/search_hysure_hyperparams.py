import argparse
import json
from pathlib import Path

import numpy as np
import optuna
from scipy.io import loadmat

from cubert_pansharp.hysure import run_hysure


DEFAULT_INPUT_PATH = Path("~/ssd/UniBwM/cubert_scenario_30m/data_aligned_400_wald_full/121.mat")


def load_dataset(input_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = loadmat(input_path.expanduser())
    hsi = data["hsi"]
    msi = data["msi"]
    gt = data["gt"]
    return hsi, msi, gt


def build_band_groups(num_hsi_bands: int) -> list[list[int]]:
    band_indices = list(range(1, num_hsi_bands + 1))
    return [band_indices]


def make_objective(hsi: np.ndarray, msi: np.ndarray, gt: np.ndarray):
    band_groups = build_band_groups(hsi.shape[2])

    def objective(trial: optuna.Trial) -> float:
        # downsamp_factor = trial.suggest_categorical("downsamp_factor", [2, 4])
        p = trial.suggest_int("p", 4, min(24, hsi.shape[2]))
        lambda_r = trial.suggest_float("lambda_r", 1e-3, 1e3, log=True)
        lambda_b = trial.suggest_float("lambda_b", 1e-3, 1e3, log=True)
        lambda_phi = trial.suggest_float("lambda_phi", 1e-4, 1e0, log=True)
        lambda_m = trial.suggest_float("lambda_m", 1e-4, 1e0, log=True)
        mu = trial.suggest_float("mu", 1e-3, 1e0, log=True)
        hsize_h = trial.suggest_categorical("hsize_h", [3, 5, 7, 9])
        hsize_w = trial.suggest_categorical("hsize_w", [3, 5, 7, 9])
        shift = trial.suggest_int("shift", 0, 3)
        blur_center = trial.suggest_int("blur_center", -2, 2)
        basis_type = trial.suggest_categorical("basis_type", ["SVD", "VCA"])
        iters = trial.suggest_categorical("iters", [100, 150, 200])

        z, _, _, _ = run_hysure(
            hsi,
            msi[:, :, np.newaxis] if msi.ndim == 2 else msi,
            downsamp_factor=4,
            intersection=band_groups,
            contiguous=band_groups,
            p=p,
            lambda_r=lambda_r,
            lambda_b=lambda_b,
            hsize_h=hsize_h,
            hsize_w=hsize_w,
            shift=shift,
            blur_center=blur_center,
            basis_type=basis_type,
            lambda_phi=lambda_phi,
            lambda_m=lambda_m,
            mu=mu,
            iters=iters,
        )

        if z.shape != gt.shape:
            raise ValueError(f"Shape mismatch: prediction {z.shape} vs gt {gt.shape}")

        mse = float(np.mean((z - gt) ** 2))
        trial.set_user_attr("mse", mse)
        trial.set_user_attr("z_shape", list(z.shape))
        return mse

    return objective


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter search for HySure on a single Cubert sample")
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH, help="Path to the .mat file used in the notebook")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of Optuna trials")
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of trials to run in parallel inside this process")
    parser.add_argument("--timeout", type=int, default=None, help="Optional timeout in seconds")
    parser.add_argument("--study-name", type=str, default="hysure_mse_search", help="Optuna study name")
    parser.add_argument("--storage", type=str, default=None, help="Optional Optuna storage URL, e.g. sqlite:///hysure_search.db")
    parser.add_argument("--output", type=Path, default=Path("hysure_hyperparam_search.json"), help="Path to write the best trial summary")
    args = parser.parse_args()

    hsi, msi, gt = load_dataset(args.input_path)

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction="minimize",
        study_name=args.study_name,
        sampler=sampler,
        storage=args.storage,
        load_if_exists=bool(args.storage),
    )

    if args.n_jobs != 1 and args.storage is None:
        print(
            "Warning: n_jobs > 1 uses thread-based parallelism in a single process. "
            "For true multi-process parallelism, pass a shared storage URL such as SQLite/PostgreSQL."
        )

    study.optimize(
        make_objective(hsi, msi, gt),
        n_trials=args.n_trials,
        timeout=args.timeout,
        n_jobs=args.n_jobs,
    )

    best_trial = study.best_trial
    result = {
        "input_path": str(args.input_path.expanduser()),
        "best_value_mse": float(best_trial.value),
        "best_params": best_trial.params,
        "best_trial_number": best_trial.number,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")

    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()