"""Plot accuracy vs median latency, one point per benchmark run."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"fp16": "tab:blue", "int8": "tab:orange"}


def point_label(row: pd.Series) -> str:
    name = row["model"].split("/")[-1].replace("-Instruct", "")
    return name if row.get("image_splitting", True) else f"{name}, no tiling"


def plot(results: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    if "image_splitting" not in results:
        results = results.assign(image_splitting=True)
    for (precision, splitting), rows in results.groupby(["precision", "image_splitting"]):
        color = COLORS.get(precision)
        ax.errorbar(
            rows["latency_median_ms"], rows["accuracy"] * 100,
            xerr=[[0] * len(rows), rows["latency_p90_ms"] - rows["latency_median_ms"]],
            fmt="o" if splitting else "s", color=color, markerfacecolor=color if splitting else "white",
            label=precision.upper() + ("" if splitting else ", no tiling"), capsize=3, markersize=8,
        )
        for _, row in rows.iterrows():
            ax.annotate(point_label(row), (row["latency_median_ms"], row["accuracy"] * 100),
                        textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xlabel("Latency per question, ms (marker = median, bar = up to p90)")
    ax.set_ylabel("TextVQA accuracy, % (500 val samples)")
    ax.set_title(f"SmolVLM on {results['gpu'].iloc[0]}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/results.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/accuracy_vs_latency.png"))
    args = parser.parse_args()
    plot(pd.read_csv(args.results), args.out)


if __name__ == "__main__":
    main()
