#!/usr/bin/env python3
"""Check shared KV, decode checkpoints and preemption through the RK3588 SSE server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import subprocess
from threading import Barrier
import time

from slot_batch_sse import drained_kv as drained, health, request, stream


PAGE = 128
POOL = 1024


def generate(port, model, prompt, count, cache=True):
    body = dict(request(prompt, count, cache_prompt=cache), model=model, temperature=0.0)
    result = stream(port, body)
    assert result["status"] == 200, result
    assert result["usage"]["prompt_tokens"] == len(prompt), result
    return result


def cached(result):
    return result["usage"]["prompt_tokens_details"]["cached_tokens"]


def burst(port, model, prompts, count, cache):
    barrier = Barrier(len(prompts))

    def send(prompt):
        barrier.wait()
        return generate(port, model, prompt, count, cache)

    with ThreadPoolExecutor(max_workers=len(prompts)) as workers:
        results = list(workers.map(send, prompts))
    assert max(r["begin"] for r in results) < min(r["end"] for r in results), results
    return results


def forks(port, model):
    prefix = list(range(1000, 1000 + PAGE))
    initial = drained(port)
    before = initial["batch_prefix"]
    # Distinct second pages teach the hybrid cache its common branch point.
    for suffix in (63, 64):
        generate(port, model, prefix + [suffix] * PAGE, 1)
    seed_health = drained(port)
    seeded = seed_health["batch_prefix"]
    assert (seed_health["kv_cpu_metadata_bytes_estimate"] - initial["kv_cpu_metadata_bytes_estimate"]
            == seeded["sealed_metadata_bytes"] - before["sealed_metadata_bytes"]), seed_health
    prompts = [prefix + [token] * 16 for token in (700, 701)]
    hot = burst(port, model, prompts, 8, True)
    after = drained(port)["batch_prefix"]
    assert all(cached(r) == PAGE for r in hot), hot
    assert after["hits"] - seeded["hits"] == len(hot), (seeded, after)
    # Each hybrid checkpoint owns its execution's first page. Dense
    # requests share that page by content.
    expected_seals = 4 if "ssm_pool" in after else 3
    assert seeded["blocks_sealed"] - before["blocks_sealed"] == expected_seals, (before, seeded)
    assert seeded["sealed_metadata_bytes"] > before["sealed_metadata_bytes"]
    if "ssm_pool" in after:
        assert after["ssm_pool"]["copy_hits"] - seeded["ssm_pool"]["copy_hits"] == 2, after
    cold = [generate(port, model, prompt, 8, False) for prompt in prompts]
    assert all(cached(r) == 0 for r in cold), cold
    assert len({r["text"] for r in hot}) == len(prompts), hot
    for actual, expected in zip(hot, cold):
        for key in ("text", "finish_reason"):
            assert actual[key] == expected[key], (actual, expected)
        assert actual["usage"]["completion_tokens"] == expected["usage"]["completion_tokens"]
    return {"seeded": seeded, "after": after, "hot": hot, "cold": cold}


def history(port, model, model_path):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    stem = encode("The list of the largest cities in the world, with populations and countries, begins: 1. ")
    prompt = [1881] * (2 * PAGE - 2 - len(stem)) + stem
    turns = []
    before = drained(port)["batch_prefix"]["ssm_pool"]
    for boundary in (2 * PAGE, 3 * PAGE):
        source = generate(port, model, prompt, 5)
        emitted = encode(source["text"])
        assert len(emitted) == source["usage"]["completion_tokens"] == 5, (source, emitted)
        # Only sampled rows actually forwarded into the model contribute to KV.
        assert len(prompt) < boundary <= len(prompt) + len(emitted) - 1
        next_prompt = prompt + emitted + encode("\n\nNow list their countries in the same order.")
        cold = generate(port, model, next_prompt, 5, False)
        warm = generate(port, model, next_prompt, 5)
        assert cached(warm) == boundary and cached(cold) == 0, (warm, cold)
        assert warm["ttft_ms"] < cold["ttft_ms"], (warm, cold)
        turns.append({"boundary": boundary, "source": source, "warm": warm, "cold": cold})
        prompt = next_prompt + encode(warm["text"])
        prompt += [1881] * (3 * PAGE - 2 - len(prompt) - len(stem)) + stem
    after = drained(port)["batch_prefix"]["ssm_pool"]
    assert after["zero_copy_hits"] >= before["zero_copy_hits"] + len(turns), (before, after)
    return {"turns": turns, "before": before, "after": after}


def pressure(port, model, cycles):
    before = drained(port)
    # Each prompt occupies two pages and needs a third early in decode.
    # Eight private pages cannot cover all four streams simultaneously.
    prompts = [[700 + i] * (2 * PAGE - 24) for i in range(4)]
    output_tokens = 48
    rss = []
    bursts = []
    for _ in range(cycles):
        results = burst(port, model, prompts, output_tokens, False)
        for r in results:
            assert r["finish_reason"] == "length" and r["usage"]["completion_tokens"] == output_tokens, r
        after = drained(port)
        rss.append(after["rss_kib"])
        bursts.append(results)
    # For this one-page decode growth, allow one full replay per stream on
    # average. Re-admitting a history into two pages when it needs three
    # repeatedly exceeds both bounds even though the streams still finish.
    preemptions = after["batch"]["preemptions"] - before["batch"]["preemptions"]
    replayed = after["batch"]["recomputed_rows"] - before["batch"]["recomputed_rows"]
    assert after["batch"]["admit_deferred_kv"] > before["batch"]["admit_deferred_kv"], after
    assert 0 < preemptions <= cycles * len(prompts), (preemptions, after)
    assert 0 < replayed <= cycles * sum(len(p) + output_tokens - 1 for p in prompts), (replayed, after)
    assert max(rss[-3:]) - min(rss[-3:]) < 16 * 1024, rss
    return {"before": before, "after": after, "bursts": bursts, "rss_kib": rss}


@contextmanager
def server(args, checkpoint_slots=None):
    log = args.report.with_suffix(".log")
    if checkpoint_slots is not None:
        log = log.with_name(f"{log.stem}-ssm-{checkpoint_slots}.log")
    try:
        health(args.port)
    except ConnectionRefusedError:
        pass
    else:
        raise RuntimeError(f"port {args.port} is in use")
    command = [str(args.binary), "-m", str(args.model), "--ctx-size", "2048",
               "--parallel", "4", "--ubatch-size", "128", "--kv-pool-tokens", str(POOL),
               "--no-tune"]
    if checkpoint_slots is not None:
        command += ["--ctx-checkpoints", str(checkpoint_slots)]
    command += ["serve", "--host", "127.0.0.1", "--port", str(args.port)]
    with log.open("w") as writer:
        env = dict(os.environ, RUST_LOG="info")
        env.pop("OPEN_RKNPU_API_KEY", None)
        p = subprocess.Popen(command, stdout=writer, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                if p.poll() is not None:
                    raise RuntimeError(f"server exited, see {log}")
                try:
                    if health(args.port)["parallel"] == 4:
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError(f"server startup timed out, see {log}")
            yield command
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--port", type=int, default=18931)
    args = parser.parse_args()
    if args.cycles < 3:
        parser.error("RSS stability needs at least three pressure cycles")
    result = {}
    args.report.parent.mkdir(parents=True, exist_ok=True)

    def record(name, value):
        result[name] = value
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(f"{name} passed", flush=True)

    with server(args) as command:
        initial = drained(args.port)
        prefix = initial["batch_prefix"]
        assert prefix["page_size"] == PAGE and prefix["kv_pool_tokens"] == POOL, prefix
        if "ssm_pool" in prefix:
            ssm = prefix["ssm_pool"]
            assert ssm["total_slots"] == 8 and ssm["allocated_slots"] == ssm["allocated_bytes"] == 0, ssm
            assert ssm["slot_bytes"] > 0 and ssm["capacity_bytes"] == ssm["slot_bytes"] * 8, ssm
        model = initial["model"]
        record("server", {"command": command, "initial": initial})
        record("forks", forks(args.port, model))
        if "ssm_pool" in prefix:
            record("history", history(args.port, model, args.model))
            for ssm in (result["forks"]["after"]["ssm_pool"], result["history"]["after"]):
                assert 0 < ssm["cached_slots"] <= ssm["allocated_slots"] <= ssm["total_slots"], ssm
                assert ssm["allocated_bytes"] == ssm["allocated_slots"] * ssm["slot_bytes"], ssm
        record("pressure", pressure(args.port, model, args.cycles))
        # Fill an uncached request to the pool limit. Its last sampled token
        # finishes with an ordinary length stop under the larger context limit.
        capped = generate(args.port, model, [700] * (POOL - 5), 12, False)
        assert capped["finish_reason"] == "length" and capped["usage"]["completion_tokens"] == 5, capped
        record("capped", capped)
        final = drained(args.port)
        assert final["batch_prefix"]["sealed_metadata_bytes"] == 0, final
        assert final["kv_cpu_metadata_bytes_estimate"] == initial["kv_cpu_metadata_bytes_estimate"], final
        record("final", final)

    log = args.report.with_suffix(".log").read_text()
    headroom = {int(domain): int(size) for domain, size in
                re.findall(r"IOMMU domain (\d+):.*?estimated headroom=(\d+) B", log)}
    assert headroom and min(headroom.values()) > 0, headroom
    assert not re.search(r"out of memory|dma map .* fail|iommu.*fault|submit failed", log, re.I), args.report
    record("iova_headroom_bytes", headroom)
    if "ssm_pool" in prefix:
        with server(args, checkpoint_slots=0):
            prompt = list(range(1500, 1500 + PAGE)) + [701] * 16
            responses = [generate(args.port, model, prompt, 4) for _ in range(2)]
            for response in responses:
                assert response["finish_reason"] == "length" and cached(response) == 0, response
            status = drained(args.port)["batch_prefix"]
            assert status["ssm_pool"]["total_slots"] == status["ssm_pool"]["captures"] == 0, status
            assert status["blocks_sealed"] == status["cached_blocks"] == 0, status
            assert status["ssm_pool"]["allocated_slots"] == status["ssm_pool"]["allocated_bytes"] == 0, status
            record("zero_checkpoint_budget", {"responses": responses, "pool": status})


if __name__ == "__main__":
    main()
