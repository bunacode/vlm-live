"""Latency, throughput and GPU memory statistics for a benchmark run."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class LatencySummary:
    median_ms: float
    p90_ms: float
    tokens_per_second: float


def summarize_latency(latencies_ms: list[float], new_tokens: list[int]) -> LatencySummary:
    total_seconds = sum(latencies_ms) / 1000
    return LatencySummary(
        median_ms=float(np.percentile(latencies_ms, 50)),
        p90_ms=float(np.percentile(latencies_ms, 90)),
        # Whole generate() time, so prefill (image encoding + prompt) is included.
        tokens_per_second=sum(new_tokens) / total_seconds,
    )


def reset_peak_gpu_memory() -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_gpu_memory_mib() -> float:
    return torch.cuda.max_memory_allocated() / 2**20
