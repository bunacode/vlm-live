"""Plot accuracy vs median latency, one point per benchmark run."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FAMILY_COLORS = {"SmolVLM": "tab:blue", "LFM": "tab:green", "Qwen": "tab:purple"}


def family(model_id: str) -> str:
    return next((f for f in FAMILY_COLORS if f.lower() in model_id.lower()), "other")


def config(row: pd.Series) -> str:
    """How the model was run: marker shape and legend text."""
    if row["precision"] == "int8":
        return "INT8"
    return "FP16" if row["image_splitting"] else "FP16, no tiling"


MARKERS = {"FP16": "o", "INT8": "^", "FP16, no tiling": "s"}


def point_label(row: pd.Series) -> str:
    name = row["model"].split("/")[-1].replace("-Instruct", "")
    return name if config(row) == "FP16" else f"{name}, {config(row).replace('FP16, ', '')}"


def plot(results: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    if "image_splitting" not in results:
        results = results.assign(image_splitting=True)
    results = results.assign(family=results["model"].map(family), config=results.apply(config, axis=1))
    for (fam, cfg), rows in results.groupby(["family", "config"]):
        color = FAMILY_COLORS.get(fam, "tab:gray")
        ax.errorbar(
            rows["latency_median_ms"], rows["accuracy"] * 100,
            xerr=[[0] * len(rows), rows["latency_p90_ms"] - rows["latency_median_ms"]],
            fmt=MARKERS[cfg], color=color, markerfacecolor=color if cfg == "FP16" else "white",
            capsize=3, markersize=8, label=f"{fam}, {cfg}",
        )
        for _, row in rows.iterrows():
            ax.annotate(point_label(row), (row["latency_median_ms"], row["accuracy"] * 100),
                        textcoords="offset points", xytext=(-6, 8), fontsize=8.5)
    ax.set_xlabel("Latency per question, ms (marker = median, bar = up to p90)")
    ax.set_ylabel("TextVQA accuracy, % (500 val questions)")
    ax.set_title(f"Small VLMs on TextVQA, batch size 1, {results['gpu'].iloc[0]}")
    ax.set_xlim(left=0, right=results["latency_p90_ms"].max() * 1.25)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")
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
