"""Compile mean evaluation metrics from one or more `evaluate_model.py` output
.txt files into a single, copy-pastable markdown table.

Each result file is a tab-separated file written by `evaluate_model.py`: a few
`#`-prefixed metadata comment lines, then a header row (`batch_idx  qnr  d_lambda
d_s  PSNR(PAN)  PSNR(HSI)  SSIM  SAM  L1-Loss  MSE  [Inference(ms)]`), one row per
batch, a blank line, then a final `mean  ...` row. This script reads the `mean`
row for each column's headline value (mapping columns by name, order-independent,
so it does not need to be told which protocol produced the file) and computes the
population variance of that column from the individual per-batch rows above it,
since evaluate_model.py doesn't record variance itself.

Usage:
    python scripts/compile_table.py "Bicubic=path/to/bicubic/model_results_regression.txt" \\
                                     "GS=path/to/gs/model_results_regression.txt" \\
                                     ... \\
                                     --title "UniBwM - Genuine SR 400->800" \\
                                     --output table_unibwm_800.md

Wald-protocol result files (`--wald`) were produced by an evaluate_model.py
version that never recorded an Inference(ms) column; pass `--wald` to omit that
column from the table instead of printing "N/A" for every row.
"""
import argparse
import statistics
from pathlib import Path

# (column name in the .txt header, column label in the markdown table, decimal places)
METRIC_COLUMNS = [
    ("PSNR(PAN)", "PSNR (PAN) [dB] $(\\uparrow)$", 4),
    ("PSNR(HSI)", "PSNR (HSI) [dB] $(\\uparrow)$", 4),
    ("SSIM", "SSIM $(\\uparrow)$", 4),
    ("SAM", "SAM [rad] $(\\downarrow)$", 4),
    ("d_s", "$D_s (\\downarrow)$", 4),
    ("d_lambda", "$D_\\lambda (\\downarrow)$", 4),
    ("qnr", "QNR $(\\uparrow)$", 4),
]
INFERENCE_KEY = "Inference(ms)"
INFERENCE_LABEL = "Inference [ms] $(\\downarrow)$"


def parse_results_file(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Read a results file, returning (mean_values, variance_values), both keyed by column name.

    `mean_values` comes straight from the file's own trailing `mean` row (as written by
    evaluate_model.py). `variance_values` is the population variance of each column,
    computed here from the individual per-batch rows above that `mean` row, since
    evaluate_model.py itself never records variance.
    """
    header: list[str] | None = None
    mean_row: list[str] | None = None
    batch_values: dict[str, list[float]] = {}
    with open(path) as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            cells = line.split("\t")
            if header is None:
                header = [c.strip() for c in cells]
                batch_values = {name: [] for name in header if name != "batch_idx"}
                continue
            if cells[0].strip() == "mean":
                mean_row = cells
                break
            for name, val in zip(header, cells):
                if name == "batch_idx":
                    continue
                try:
                    batch_values[name].append(float(val))
                except ValueError:
                    continue
    if header is None or mean_row is None:
        raise ValueError(f"Could not find a header row and a 'mean' row in {path}")

    mean_values: dict[str, float] = {}
    for name, val in zip(header, mean_row):
        if name == "batch_idx":
            continue
        try:
            mean_values[name] = float(val)
        except ValueError:
            continue

    variance_values: dict[str, float] = {
        name: statistics.pvariance(vals) for name, vals in batch_values.items() if vals
    }
    return mean_values, variance_values


def format_inference(ms: float) -> str:
    if ms < 100_000:
        return f"{ms:,.2f}"
    return f"{ms:,.1f}"


def build_table(
    rows: list[tuple[str, dict[str, float], dict[str, float]]], include_inference: bool
) -> str:
    # Pad the Model column to the widest row label (and at least "Model" itself), so the
    # first column lines up across the header, separator, and every data row regardless
    # of how long individual model names are.
    model_col_width = max([len("Model")] + [len(name) for name, _, _ in rows])

    # Format every row's cells up front so the separator can be sized off the actual
    # values (4 decimals + the "value ± variance" suffix + the 1-space/5-space padding
    # used below) rather than off the (usually much longer) header labels.
    formatted_rows: list[tuple[str, list[str]]] = []
    for name, values, variances in rows:
        cells = []
        for key, _, decimals in METRIC_COLUMNS:
            v = values.get(key)
            var = variances.get(key)
            if v is None:
                cells.append("N/A")
            elif var is None:
                cells.append(f"{v:.{decimals}f}")
            else:
                cells.append(f"{v:.{decimals}f} ± {var:.4f}")
        if include_inference:
            v = values.get(INFERENCE_KEY)
            var = variances.get(INFERENCE_KEY)
            if v is None:
                cells.append("N/A")
            elif var is None:
                cells.append(format_inference(v))
            else:
                cells.append(f"{format_inference(v)} ± {var:.4f}")
        formatted_rows.append((name, cells))

    n_value_cols = len(METRIC_COLUMNS) + (1 if include_inference else 0)
    # Each data cell is rendered as " " + value + "     " (1 leading + 5 trailing spaces,
    # see below), so that's the width the separator dashes should span for that column.
    value_col_widths = [
        max((len(r[1][i]) for r in formatted_rows), default=0) + 6 for i in range(n_value_cols)
    ]

    header_labels = ["Model".ljust(model_col_width)] + [label for _, label, _ in METRIC_COLUMNS]
    if include_inference:
        header_labels.append(INFERENCE_LABEL)

    header_line = "| " + " | ".join(header_labels) + " |"
    sep_widths = [model_col_width] + value_col_widths
    sep_line = "| " + " | ".join("-" * w for w in sep_widths) + " |"

    data_lines = []
    for name, cells in formatted_rows:
        # 1 space padding after the (now equally-wide) Model column, 5 spaces between
        # each value and the next column
        line = "| " + name.ljust(model_col_width) + " |" + "".join(" " + c + "     |" for c in cells)
        data_lines.append(line)

    return "\n".join([header_line, sep_line] + data_lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "results",
        nargs="+",
        help='One or more "Label=path/to/model_results_*.txt" entries, in the order '
        "they should appear as table rows.",
    )
    parser.add_argument(
        "--wald",
        action="store_true",
        help="Wald-protocol result files have no Inference(ms) column; pass this to "
        "omit that column from the table instead of printing N/A for every row.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional markdown heading (### ...) printed above the table.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file to write the markdown output to, in addition to stdout.",
    )
    args = parser.parse_args()

    rows: list[tuple[str, dict[str, float], dict[str, float]]] = []
    for entry in args.results:
        if "=" not in entry:
            parser.error(f"Expected 'Label=path' but got: {entry}")
        label, path_str = entry.split("=", 1)
        path = Path(path_str).expanduser()
        if not path.is_file():
            parser.error(f"File not found: {path}")
        mean_values, variance_values = parse_results_file(path)
        rows.append((label, mean_values, variance_values))

    include_inference = not args.wald

    output_lines = []
    if args.title:
        output_lines.append(f"### {args.title}\n")
    output_lines.append("```markdown")
    output_lines.append(build_table(rows, include_inference))
    output_lines.append("```")
    output_text = "\n".join(output_lines)

    print(output_text)
    if args.output:
        args.output.write_text(output_text + "\n")
        print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
