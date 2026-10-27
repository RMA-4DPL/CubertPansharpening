"""Compile results/metrics_shared_ops.md, the counterpart of results/metrics.md with shared evaluation operators.

For every model, scenario and scale, the table combines two `evaluate_model.py` output files of the model folder:
- `model_results_shared_operators.txt` (run_eval_shared_ops_*.sh): PSNR (PAN), PSNR (HSI), SSIM, SAM and the
  inference time, computed with one frozen PSF/SRF pair per dataset shared by every method.
- `model_results_regression.txt`: D_s, D_lambda and QNR, which do not depend on the PSF/SRF.

A missing file leaves its cells empty, and is listed at the end of the document so that evaluation can be run later.

Usage:
    python scripts/compile_shared_ops_metrics.py [--output results/metrics_shared_ops.md]
"""
import argparse
import math
from pathlib import Path

from compile_table import format_inference, parse_results_file

SCENES = [
    ("UniBwM", Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m/outputs"), "cubert30m"),
    ("Storkow", Path("/mnt/userdata/darcou/ssd/UniBwM/scene_1_storkow_2026/outputs"), "storkow"),
]

# (section title, section description, [(dataset suffix of the model folders, table title)])
SCENARIOS = [
    (
        "Wald protocol full",
        "The LR-HSI and the PAN are both derived from the original HSI. The PSF is the handpicked Wald PSF and the "
        "SRF the one used to synthesise the PAN, recovered exactly with non-negative least squares.",
        [("wald_full", "Wald protocol full at X4"), ("wald_full_x2", "Wald protocol full at X2")],
    ),
    (
        "Wald protocol with real auxiliary image",
        "The LR-HSI is derived from the original HSI and the PAN is the real auxiliary image. The PSF is the handpicked "
        "Wald PSF and the SRF is estimated on the train split.",
        [("wald", "Wald protocol partial at X4"), ("wald_x2", "Wald protocol partial at X2")],
    ),
    (
        "Genuine super resolution",
        "The PSF and SRF are estimated on the train split.",
        [("800", "Genuine super resolution")],
    ),
    (
        "Genuine super resolution with aligned bands",
        "The PSF and SRF are estimated on the train split of the band-aligned dataset.",
        [("800_ba", "Genuine super resolution with aligned bands")],
    ),
]

MODELS = [
    ("bicubic", "Bicubic"),
    ("gs", "GS"),
    ("hysure", "HySure"),
    ("daem", "DAEM"),
    ("rcam", "RCAM"),
    ("mossfuse", "MossFuse"),
    ("inr", "INR"),
    ("snlsr", "SNLSR"),
]

SHARED_OPS_FILE = "model_results_shared_operators.txt"
QNR_FILE = "model_results_regression.txt"

# (column name in the .txt header, column label, source file, higher is better)
COLUMNS = [
    ("PSNR(PAN)", "PSNR (PAN) [dB] $(\\uparrow)$", SHARED_OPS_FILE, True),
    ("PSNR(HSI)", "PSNR (HSI) [dB] $(\\uparrow)$", SHARED_OPS_FILE, True),
    ("SSIM", "SSIM $(\\uparrow)$", SHARED_OPS_FILE, True),
    ("SAM", "SAM [rad] $(\\downarrow)$", SHARED_OPS_FILE, False),
    ("d_s", "$D_s (\\downarrow)$", QNR_FILE, False),
    ("d_lambda", "$D_\\lambda (\\downarrow)$", QNR_FILE, False),
    ("qnr", "QNR $(\\uparrow)$", QNR_FILE, True),
    ("Inference(ms)", "Inference [ms] $(\\downarrow)$", SHARED_OPS_FILE, False),
]


def read_means(path: Path) -> dict[str, float] | None:
    if not path.is_file():
        return None
    return parse_results_file(path)[0]


def format_value(key: str, value: float | None) -> str:
    if value is None or math.isnan(value):
        return ""
    if math.isinf(value):
        return "inf"
    if key == "Inference(ms)":
        return format_inference(value)
    return f"{value:.4f}"


def build_table(rows: list[tuple[str, dict[str, float]]]) -> str:
    # Best finite value of each column, highlighted in bold as in results/metrics.md
    best = {}
    for key, _, _, higher_is_better in COLUMNS:
        values = [v[key] for _, v in rows if math.isfinite(v.get(key, math.nan))]
        if values:
            best[key] = max(values) if higher_is_better else min(values)

    cells = [
        [name] + [
            f"**{format_value(key, values.get(key))}**" if key in best and values.get(key) == best[key]
            else format_value(key, values.get(key))
            for key, _, _, _ in COLUMNS
        ]
        for name, values in rows
    ]
    header = ["Model"] + [label for _, label, _, _ in COLUMNS]
    # Columns padded to their widest value (header labels are left longer, as in results/metrics.md)
    widths = [max([len(row[i]) for row in cells] + [len(header[0]) if i == 0 else 3]) for i in range(len(header))]

    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("-" * w for w in widths) + " |"]
    lines += ["| " + " | ".join(cell.ljust(w) for cell, w in zip(row, widths)) + " |" for row in cells]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "metrics_shared_ops.md")
    args = parser.parse_args()

    missing: dict[str, list[Path]] = {SHARED_OPS_FILE: [], QNR_FILE: []}
    stale: list[Path] = []
    sections = [
        "# Model comparison with shared evaluation operators",
        "",
        "Same evaluation as `metrics.md`, except that PSNR (PAN), SSIM (through the SRF) and PSNR (HSI), SAM (through "
        "the PSF) are computed for every method with one frozen PSF/SRF pair per dataset, instead of each model's own "
        "jointly learned operators (or arbitrary ones for the methods without learned operators). The operators were "
        "estimated independently of the methods. $D_s$, $D_\\lambda$ and QNR do not depend on the operators and come "
        f"from `{QNR_FILE}`. Empty cells are evaluations still to run, listed at the end of this document.",
        "",
        "Generated by `scripts/compile_shared_ops_metrics.py`, do not edit by hand.",
    ]

    for section_title, description, datasets in SCENARIOS:
        sections += ["", f"## {section_title}", "", description]
        for dataset, table_title in datasets:
            for scene_name, outputs_dir, tag in SCENES:
                rows = []
                for model, model_name in MODELS:
                    model_dir = outputs_dir / f"{model}_{tag}_{dataset}"
                    if not model_dir.is_dir():
                        continue
                    values = {}
                    for file_name in (SHARED_OPS_FILE, QNR_FILE):
                        means = read_means(model_dir / file_name)
                        if means is None:
                            missing[file_name].append(model_dir)
                            continue
                        values.update({key: means[key] for key, _, source, _ in COLUMNS if source == file_name and key in means})
                    checkpoint = model_dir / "model_final.pth"
                    if (model_dir / QNR_FILE).is_file() and checkpoint.is_file() and (model_dir / QNR_FILE).stat().st_mtime < checkpoint.stat().st_mtime:
                        stale.append(model_dir)
                    rows.append((model_name, values))
                if rows:
                    sections += ["", f"### {table_title} - {scene_name} Test Split", "", build_table(rows)]

    sections += ["", "## Missing evaluations", ""]
    for file_name, label in ((QNR_FILE, "QNR, $D_s$ and $D_\\lambda$"), (SHARED_OPS_FILE, "shared-operator PSNR, SSIM and SAM")):
        sections.append(f"No `{file_name}` ({label} left empty):")
        sections += [f"- `{path}`" for path in missing[file_name]] or ["- none"]
        sections.append("")
    sections.append(f"`{QNR_FILE}` older than `model_final.pth` (QNR possibly computed on a previous version of the model):")
    sections += [f"- `{path}`" for path in stale] or ["- none"]

    args.output.write_text("\n".join(sections) + "\n")
    print(f"Written to {args.output}")
    for file_name, paths in missing.items():
        print(f"{len(paths)} model(s) without {file_name}")
    print(f"{len(stale)} model(s) with a possibly stale {QNR_FILE}")


if __name__ == "__main__":
    main()
