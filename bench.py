"""Benchmark one model config (model x precision) on a fixed TextVQA subset.

Example:
    python bench.py --model smolvlm-256m --precision fp16 --limit 20
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch

from src.data import (
    DEFAULT_SUBSET_PATH, VQASample, load_split, load_subset, load_subset_ids,
    make_subset_ids, save_subset_ids, vqa_accuracy,
)
from src.measure import peak_gpu_memory_mib, reset_peak_gpu_memory, summarize_latency
from src.models import MODEL_IDS, PRECISIONS, VisionLanguageModel

PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(MODEL_IDS), required=True)
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--subset", type=Path, default=DEFAULT_SUBSET_PATH)
    parser.add_argument("--subset-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="only score the first N subset samples (smoke test)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--no-image-splitting", action="store_true",
                        help="one 512 px view per image instead of tiling (SmolVLM and LFM only)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def ensure_subset(path: Path, size: int, seed: int) -> list[str]:
    if not path.exists():
        print(f"Creating subset of {size} question ids with seed {seed} -> {path}")
        save_subset_ids(make_subset_ids(load_split(), size, seed), path, seed)
    return load_subset_ids(path)


def warm_up(model: VisionLanguageModel, samples: list[VQASample], max_new_tokens: int) -> None:
    for sample in samples:
        model.answer(sample.image, sample.question + PROMPT_SUFFIX, max_new_tokens)


def evaluate(model: VisionLanguageModel, samples: list[VQASample], max_new_tokens: int) -> list[dict]:
    records = []
    for i, sample in enumerate(samples, start=1):
        answer = model.answer(sample.image, sample.question + PROMPT_SUFFIX, max_new_tokens)
        records.append({
            "question_id": sample.question_id,
            "question": sample.question,
            "prediction": answer.text,
            "answers": sample.answers,
            "accuracy": vqa_accuracy(answer.text, sample.answers),
            "latency_ms": round(answer.latency_ms, 2),
            "new_tokens": answer.new_tokens,
        })
        if i % 50 == 0 or i == len(samples):
            running = sum(r["accuracy"] for r in records) / len(records)
            print(f"  {i}/{len(samples)}  running accuracy {running:.3f}")
    return records


def summarize_run(args: argparse.Namespace, records: list[dict], peak_mib: float) -> dict:
    latency = summarize_latency([r["latency_ms"] for r in records], [r["new_tokens"] for r in records])
    return {
        "model": MODEL_IDS[args.model],
        "precision": args.precision,
        "image_splitting": not args.no_image_splitting,
        "n_samples": len(records),
        "accuracy": round(sum(r["accuracy"] for r in records) / len(records), 4),
        "latency_median_ms": round(latency.median_ms, 1),
        "latency_p90_ms": round(latency.p90_ms, 1),
        "tokens_per_s": round(latency.tokens_per_second, 1),
        "peak_gpu_mem_mib": round(peak_mib),
        "max_new_tokens": args.max_new_tokens,
        "gpu": torch.cuda.get_device_name(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


RUN_KEY = ["model", "precision", "image_splitting"]


def upsert_results_row(csv_path: Path, row: dict) -> None:
    """Replace any earlier row for the same run config, keep the others."""
    table = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    if not table.empty:
        if "image_splitting" not in table:
            table.insert(2, "image_splitting", True)  # rows from before the flag existed
        same_run = (table[RUN_KEY] == pd.Series(row)[RUN_KEY]).all(axis=1)
        table = table[~same_run]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.sort_values(RUN_KEY, ascending=[True, True, False]).to_csv(csv_path, index=False)


def main() -> None:
    args = parse_args()
    ids = ensure_subset(args.subset, args.subset_size, args.seed)
    samples = load_subset(ids[: args.limit] if args.limit else ids)
    tiling = "no image splitting" if args.no_image_splitting else "default image splitting"
    print(f"Loaded {len(samples)} samples. Model {MODEL_IDS[args.model]} ({args.precision}, {tiling})")

    reset_peak_gpu_memory()
    model = VisionLanguageModel(args.model, args.precision, image_splitting=not args.no_image_splitting)
    warm_up(model, samples[: args.warmup], args.max_new_tokens)
    records = evaluate(model, samples, args.max_new_tokens)
    summary = summarize_run(args, records, peak_gpu_memory_mib())
    print(json.dumps(summary, indent=2))

    run_name = f"{args.model}_{args.precision}"
    run_name += "_nosplit" if args.no_image_splitting else ""
    run_name += "_smoke" if args.limit else ""
    predictions_path = args.results_dir / "predictions" / f"{run_name}.jsonl"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(f"Wrote {predictions_path}")
    if args.limit:
        print("--limit set: smoke test only, results.csv not updated")
        return
    upsert_results_row(args.results_dir / "results.csv", summary)
    print(f"Updated {args.results_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
