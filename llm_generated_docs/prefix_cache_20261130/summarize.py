#!/usr/bin/env python3
"""Summarize paired SSE JSON reports."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def quantiles(samples):
    samples = sorted(samples)
    if not samples:
        return {}
    return {"n": len(samples), "p50": median(samples),
            "p95": samples[round(0.95 * (len(samples) - 1))]}


def completion(result):
    return result["text"], result["finish_reason"], result["usage"]["completion_tokens"]


def mixed_metrics(runs, reference_runs):
    if len(runs) != len(reference_runs) or any(
        len(run[group]) != len(ref[group])
        for run, ref in zip(runs, reference_runs) for group in ("long", "short")
    ):
        raise ValueError("Benchmark runs must match the number and sizes of the continuous reference bursts")
    streams = [result for run in runs for result in run["long"] + run["short"]]
    burst_seconds = sum(
        max(r["end"] for r in run["long"] + run["short"])
        - min(r["begin"] for r in run["long"] + run["short"])
        for run in runs
    )
    tokens = sum(r["usage"]["completion_tokens"] for r in streams)
    mismatches = sum(
        completion(result) != completion(reference)
        for run, ref in zip(runs, reference_runs)
        for result, reference in zip(run["long"] + run["short"], ref["long"] + ref["short"])
    )
    metrics = {
        "bursts": len(runs), "completion_tokens": tokens, "total_burst_seconds": burst_seconds,
        "aggregate_tokens_per_s": tokens / burst_seconds,
        "different_completions_from_continuous": mismatches,
    }
    for group in ("short", "long"):
        metrics[f"{group}_ttft_ms"] = quantiles(
            r["ttft_ms"] for run in runs for r in run[group] if r["ttft_ms"] is not None
        )
        metrics[f"{group}_itl_ms"] = quantiles(
            ms for run in runs for r in run[group] for ms in r["itl_ms"]
        )
    return metrics


def paired_metrics(trials, references, stage):
    if any(len(trial[stage]) != len(ref[stage]) for trial, ref in zip(trials, references)):
        raise ValueError(f"Each trial needs the same number of {stage} as its continuous reference")
    runs = [run for trial in trials for run in trial[stage]]
    reference_runs = [run for trial in references for run in trial[stage]]
    return mixed_metrics(runs, reference_runs)


def summarize(report):
    grouped = defaultdict(list)
    baseline = {}
    for key, trial in report.items():
        width, index, _ = key.split("-", 2)
        width, index = int(width[2:]), int(index)
        profile = trial["profile"]
        grouped[width, profile].append((index, trial))
        if profile == "continuous":
            baseline[width, (index - 1) // 3] = trial
    summary = {}
    for (width, profile), indexed_trials in grouped.items():
        indexed_trials.sort(key=lambda entry: entry[0])
        trials = [trial for _, trial in indexed_trials]
        # Each round dispatches exactly three configurations, in either order.
        references = [baseline.get((width, (index - 1) // 3)) for index, _ in indexed_trials]
        if any(ref is None for ref in references):
            raise ValueError(f"np{width}-{profile} lacks a continuous reference for each round")
        runs = [run for trial in trials for run in trial["runs"]]
        prime_seconds = sum(run["prime"]["end"] - run["prime"]["begin"] for run in runs)
        mixed = paired_metrics(trials, references, "runs")
        cold_mixed = paired_metrics(trials, references, "cold_runs")
        row = {
            "seeded_mixed": mixed, "cold_mixed": cold_mixed,
            "serial_prime_ttft_ms": quantiles(
                run["prime"]["ttft_ms"] for run in runs if run["prime"]["ttft_ms"] is not None
            ),
            "serial_prime_end_to_end_ms": quantiles(
                (run["prime"]["end"] - run["prime"]["begin"]) * 1000 for run in runs
            ),
            "serial_prime_model_capture_ms": quantiles(run["prime_capture_ms"] for run in runs),
            "seeded_tokens_per_s_including_prime_time":
                mixed["completion_tokens"] / (prime_seconds + mixed["total_burst_seconds"]),
            "peak_rss_kib": [trial["peak_rss_kib"] for trial in trials],
            "drained_rss_kib": [trial["runs"][-1]["health"]["rss_kib"] for trial in trials],
            "drained_kv_payload_bytes": [trial["runs"][-1]["health"]["kv_payload_bytes"] for trial in trials],
            "drained_host_prefix_bytes": [
                trial["runs"][-1]["health"]["batch_prefix"]["host_bytes_estimate"] for trial in trials
            ],
        }
        summary[f"np{width}-{profile}"] = row
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    output = {p.stem: summarize(json.loads(p.read_text())) for p in args.reports}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
