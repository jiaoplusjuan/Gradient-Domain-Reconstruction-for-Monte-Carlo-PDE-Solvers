#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

try:
    import matplotlib
    import numpy as np
except ModuleNotFoundError as exc:
    missing = exc.name
    print(
        f"Missing Python package: {missing}\n"
        "Install dependencies with one of:\n"
        "  sudo apt install -y python3-numpy python3-matplotlib\n"
        "  conda install numpy matplotlib\n"
        "  pip install numpy matplotlib",
        file=sys.stderr,
    )
    raise SystemExit(1)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def has_header(path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#"):
                try:
                    [float(item) for item in line.split(",")]
                    return False
                except ValueError:
                    return True
    raise ValueError(f"{path} is empty")


def pick_structured_column(data, column):
    names = data.dtype.names
    if not names:
        raise ValueError("structured CSV has no column names")

    if column is None:
        if "solution_value" in names:
            column = "solution_value"
        else:
            column = names[-1]

    if isinstance(column, str):
        if column not in names:
            raise ValueError(f"column '{column}' not found; available columns: {', '.join(names)}")
        return np.asarray(data[column], dtype=np.float64), column

    index = int(column)
    if index < 0:
        index += len(names)
    if index < 0 or index >= len(names):
        raise ValueError(f"column index {column} out of range for columns: {', '.join(names)}")
    return np.asarray(data[names[index]], dtype=np.float64), names[index]


def pick_dense_column(data, column):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        return data, "all"
    if column is None:
        column = data.shape[1] - 1
    index = int(column)
    if index < 0:
        index += data.shape[1]
    if index < 0 or index >= data.shape[1]:
        raise ValueError(f"column index {column} out of range for shape {data.shape}")
    return data[:, index], str(index)


def load_grid(path, size, column):
    path = Path(path)
    if has_header(path):
        data = np.genfromtxt(path, delimiter=",", names=True, comments="#", dtype=np.float64)
        values, column_name = pick_structured_column(data, column)
    else:
        data = np.genfromtxt(path, delimiter=",", comments="#", dtype=np.float64)
        dense = np.asarray(data, dtype=np.float64)
        if dense.shape == (size, size):
            return dense, "matrix"
        if dense.ndim == 2 and dense.size == size * size:
            return dense.reshape(size, size), "matrix"
        values, column_name = pick_dense_column(dense, column)

    values = np.asarray(values, dtype=np.float64)
    expected = size * size
    if values.size != expected:
        raise ValueError(f"{path} column '{column_name}' has {values.size} values, expected {expected}")
    return values.reshape(size, size), column_name


def finite_stats(reference, candidate):
    valid = np.isfinite(reference) & np.isfinite(candidate)
    if not valid.any():
        raise ValueError("reference and candidate have no overlapping finite values")

    diff = candidate - reference
    sq = diff * diff
    return {
        "valid": valid,
        "diff": diff,
        "squared_error": sq,
        "mse": float(np.mean(sq[valid])),
        "rmse": float(np.sqrt(np.mean(sq[valid]))),
        "mae": float(np.mean(np.abs(diff[valid]))),
        "max_abs_error": float(np.max(np.abs(diff[valid]))),
    }


def symmetric_limit(data):
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return 1.0
    limit = float(np.max(np.abs(finite)))
    return limit if limit > 0 else 1.0


def save_visualization(reference, candidate, stats, output, origin, cmap):
    diff = np.where(stats["valid"], stats["diff"], np.nan)
    squared_error = np.where(stats["valid"], stats["squared_error"], np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    panels = [
        ("Reference", reference, cmap, None, None),
        ("Candidate", candidate, cmap, None, None),
        ("Candidate - Reference", diff, "coolwarm", -symmetric_limit(diff), symmetric_limit(diff)),
        ("Squared Error", squared_error, "magma", None, None),
    ]

    for ax, (title, data, panel_cmap, vmin, vmax) in zip(axes.flat, panels):
        image = ax.imshow(data, origin=origin, cmap=panel_cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"MSE={stats['mse']:.6g}, RMSE={stats['rmse']:.6g}, "
        f"MAE={stats['mae']:.6g}, MaxAbs={stats['max_abs_error']:.6g}"
    )
    fig.savefig(output, dpi=200)
    plt.close(fig)


def parse_column(value):
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def main():
    parser = argparse.ArgumentParser(
        description="Compare two 256x256 CSV solution grids by MSE and save visualization."
    )
    parser.add_argument("reference", type=Path, help="reference CSV")
    parser.add_argument("candidate", type=Path, help="candidate CSV")
    parser.add_argument("--size", type=int, default=256, help="grid side length")
    parser.add_argument(
        "--column",
        type=parse_column,
        default=None,
        help="value column name or index; default: solution_value if present, otherwise last column",
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("csv_mse_compare.png"))
    parser.add_argument("--origin", choices=("upper", "lower"), default="lower")
    parser.add_argument("--cmap", default="viridis")
    args = parser.parse_args()

    reference, ref_col = load_grid(args.reference, args.size, args.column)
    candidate, cand_col = load_grid(args.candidate, args.size, args.column)
    if reference.shape != candidate.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {candidate.shape}")

    stats = finite_stats(reference, candidate)

    print(f"reference: {args.reference} column={ref_col}")
    print(f"candidate: {args.candidate} column={cand_col}")
    print(f"shape: {reference.shape}")
    print(f"valid_values: {int(stats['valid'].sum())}/{reference.size}")
    print(f"mse: {stats['mse']:.12g}")
    print(f"rmse: {stats['rmse']:.12g}")
    print(f"mae: {stats['mae']:.12g}")
    print(f"max_abs_error: {stats['max_abs_error']:.12g}")

    save_visualization(reference, candidate, stats, args.output, args.origin, args.cmap)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
