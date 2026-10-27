"""Compute the regression QNR, D_s and D_lambda of the ground truth HR-HSI on the test splits.

The ground truth is scored as if it were a model output, with the same data loading and the same
`regression_qnr_components` call as `evaluate_model.py --qnr_type regression`, so the values are directly comparable
to the model rows of results/metrics.md and results/metrics_shared_ops.md. They give the value of each no-reference
index for a perfect reconstruction (see notebooks/29_investigate_bicubic.ipynb).

Only the Wald datasets have a ground truth (`gt` key). The genuine datasets (data_aligned_800, data_aligned_800_ba)
only contain the observed LR-HSI and PAN: they are listed in the output file as having no ground truth.

Note that `uiqi_torch` depends on the floating point precision of the GPU convolutions (TF32 is on by default in
PyTorch, as in `evaluate_model.py`). Use --no_tf32 to disable it; keep the default to compare with existing results.

Usage:
    python scripts/evaluate_gt_qnr.py --gpu_id 0 [--output results/gt_qnr.md]
"""
import argparse
import math
from pathlib import Path

import torch
from tqdm import tqdm

from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.models.metrics import regression_qnr_components
from cubert_pansharp.utils.device import load_device

SCENES = [
    ("UniBwM", Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m"), "val_splits.txt"),
    ("Storkow", Path("/mnt/userdata/darcou/ssd/UniBwM/scene_1_storkow_2026"), "subsampled_val_splits.txt"),
]

# (scenario, scale factor, dataset folder)
DATASETS = [
    ("Wald protocol full", 4, "data_aligned_400_wald_full"),
    ("Wald protocol full", 2, "data_aligned_400_wald_full_x2"),
    ("Wald protocol with real auxiliary image", 4, "data_aligned_400_wald"),
    ("Wald protocol with real auxiliary image", 2, "data_aligned_400_wald_x2"),
    ("Genuine super resolution", 2, "data_aligned_800"),
    ("Genuine super resolution with aligned bands", 2, "data_aligned_800_ba"),
]


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1))
    return mean, std


def evaluate_dataset(data_path: Path, splits_path: Path, device: torch.device, args) -> tuple[list[str], dict[str, list[float]]] | None:
    dataloader = get_dataloader(
        root_dir=data_path,
        batch_size=1,
        device=device,
        transform_cfg=None,
        augmentation_cfg=None,
        selected_files=splits_path,
        keep_in_memory=False,
        shuffle=False,
        num_workers=1,
    )
    # The dataset lists the files in directory order, not in split order
    image_names = [f.name for f in dataloader.dataset.data_files]
    scores = {"qnr": [], "d_lambda": [], "d_s": []}
    for batch in tqdm(dataloader, total=len(dataloader), desc=data_path.name):
        if "hr_hsi" not in batch:
            return None
        lr_hsi = batch["lr_hsi"].to(device)
        hr_msi = batch["hr_msi"].to(device)
        gt = batch["hr_hsi"].to(device).to(dtype=lr_hsi.dtype)
        with torch.no_grad():
            qnr, d_lambda, d_s = regression_qnr_components(
                gt, lr_hsi, hr_msi, p=args.p, q=args.q, alpha=args.alpha, beta=args.beta, window_size=args.window_size,
            )
        scores["qnr"].append(float(qnr.item()))
        scores["d_lambda"].append(float(d_lambda.item()))
        scores["d_s"].append(float(d_s.item()))
    return image_names, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "gt_qnr.md")
    parser.add_argument("--gpu_id", type=int, default=None, help="CUDA device ID. If omitted, auto-select best GPU.")
    parser.add_argument("--no_tf32", action="store_true", help="Disable TF32 convolutions (evaluate_model.py keeps them on)")
    parser.add_argument("--window_size", type=int, default=11, help="UIQI local window size")
    parser.add_argument("--p", type=float, default=1.0, help="Exponent for D_lambda")
    parser.add_argument("--q", type=float, default=1.0, help="Exponent for D_S")
    parser.add_argument("--alpha", type=float, default=1.0, help="QNR exponent alpha")
    parser.add_argument("--beta", type=float, default=1.0, help="QNR exponent beta")
    args = parser.parse_args()

    if args.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
    device = load_device(args.gpu_id)

    header = [
        "# Regression QNR of the ground truth",
        "",
        "QNR, $D_\\lambda$ and $D_s$ of the ground truth HR-HSI, computed from the LR-HSI and the PAN exactly as for the "
        "models (`regression_qnr_components`, as in `evaluate_model.py --qnr_type regression`): the value of each "
        "no-reference index for a perfect reconstruction. Mean $\\pm$ standard deviation over the test images.",
        "",
        f"Generated by `scripts/evaluate_gt_qnr.py`, window_size={args.window_size}, p={args.p}, q={args.q}, "
        f"alpha={args.alpha}, beta={args.beta}, TF32 convolutions {'off' if args.no_tf32 else 'on (as evaluate_model.py)'}.",
        "",
        "| Scene | Scenario | Scale | Dataset | Images | QNR $(\\uparrow)$ | $D_\\lambda (\\downarrow)$ | $D_s (\\downarrow)$ |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows: list[str] = []
    per_image: list[str] = []
    no_gt: list[str] = []

    def write():
        sections = header + rows + [""]
        if no_gt:
            sections += ["Datasets without ground truth (`gt` key), not evaluated:"] + no_gt + [""]
        if per_image:
            sections += ["## Per image", "", "| Scene | Dataset | Image | QNR | D_lambda | D_s |",
                         "| --- | --- | --- | --- | --- | --- |"] + per_image
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(sections) + "\n")

    for scene_name, root, split in SCENES:
        splits_path = root / split
        for scenario, scale, dataset in DATASETS:
            data_path = root / dataset
            if not data_path.is_dir():
                print(f"Skipping missing dataset {data_path}")
                continue
            result = evaluate_dataset(data_path, splits_path, device, args)
            if result is None:
                no_gt.append(f"- {scene_name}: `{data_path}` ({scenario}, X{scale})")
                write()
                continue
            image_names, scores = result
            stats = {k: mean_std(v) for k, v in scores.items()}
            rows.append(
                f"| {scene_name} | {scenario} | X{scale} | {dataset} | {len(scores['qnr'])} | "
                + " | ".join(f"{stats[k][0]:.4f} $\\pm$ {stats[k][1]:.4f}" for k in ("qnr", "d_lambda", "d_s"))
                + " |"
            )
            per_image += [
                f"| {scene_name} | {dataset} | {name} | {q:.6f} | {dl:.6f} | {ds:.6f} |"
                for name, q, dl, ds in zip(image_names, scores["qnr"], scores["d_lambda"], scores["d_s"])
            ]
            print(f"{scene_name} {dataset}: QNR={stats['qnr'][0]:.4f} D_lambda={stats['d_lambda'][0]:.4f} D_s={stats['d_s'][0]:.4f}")
            write()  # written after every dataset, so partial results survive an interruption

    write()
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
