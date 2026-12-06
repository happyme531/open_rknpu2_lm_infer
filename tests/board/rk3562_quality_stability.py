#!/usr/bin/env python3
"""Repeat identical prompts against a local OpenAI-compatible LLM endpoint.

This is an exploratory RK3562 quality/context stability harness, not an
automatic answer-quality grader. For comparable Open-vs-RKLLM runs, serialize
the same Qwen chat template here and configure the RKLLM shim to accept the
serialized prompt as plain user content (without applying another template).
Run one inference engine at a time; the optional adb sampler records process
RSS high-water and system MemAvailable while requests are in flight.
"""

from __future__ import annotations

import argparse
import http.client
import hashlib
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


SYSTEM = "请用中文简洁回答用户问题。"


def make_prompt(user: str, system: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def read_sse(url: str, api: str, model: str, prompt: str, max_tokens: int) -> dict:
    if api == "completion":
        endpoint = url.rstrip("/") + "/v1/completions"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "temperature": 0,
            "top_k": 1,
            "top_p": 0.9,
            "max_tokens": max_tokens,
        }
    else:
        endpoint = url.rstrip("/") + "/v1/chat/completions"
        # The RKLLM comparison shim used in this test has no internal template;
        # it receives the byte-identical serialized prompt as plain user text.
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "temperature": 0,
            "top_k": 1,
            "top_p": 0.9,
            "max_tokens": max_tokens,
        }

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    first_at = None
    text_parts: list[str] = []
    chunks = 0
    usage = None
    with urllib.request.urlopen(request, timeout=900) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("text") or (choice.get("delta") or {}).get("content") or ""
            if delta:
                chunks += 1
                if first_at is None:
                    first_at = time.monotonic()
                text_parts.append(delta)
    finished = time.monotonic()
    output = "".join(text_parts)
    return {
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "output_sha256": hashlib.sha256(output.encode("utf-8")).hexdigest(),
        "output": output,
        "chunks": chunks,
        "first_chunk_s": round(first_at - started, 4) if first_at else None,
        "total_s": round(finished - started, 4),
        "usage": usage,
    }


class AdbSampler:
    def __init__(self, serial: str, pid: int, interval: float):
        self.serial = serial
        self.pid = pid
        self.interval = interval
        self.samples: list[dict] = []
        self.stop_event = threading.Event()
        self.started_at = time.monotonic()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            command = (
                f"awk '/^(VmRSS|VmHWM):/{{printf \"%s=%s \", $1, $2}}' /proc/{self.pid}/status; "
                "awk '/^MemAvailable:/{printf \"MemAvailable=%s\\n\", $2}' /proc/meminfo"
            )
            try:
                result = subprocess.run(
                    ["adb", "-s", self.serial, "shell", command],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                fields = {}
                for item in result.stdout.strip().split():
                    if "=" in item:
                        key, value = item.split("=", 1)
                        key = key.rstrip(":")
                        fields[key] = int(value)
                if fields:
                    fields["elapsed_s"] = round(time.monotonic() - self.started_at, 3)
                    self.samples.append(fields)
            except (subprocess.SubprocessError, ValueError):
                pass
            self.stop_event.wait(self.interval)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Base URL, e.g. http://127.0.0.1:8080")
    parser.add_argument("--api", choices=("completion", "chat"), required=True)
    parser.add_argument("--model", default="qwen2.5-0.5b-instruct")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--system", default=SYSTEM)
    parser.add_argument("--adb-serial")
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("prompts", nargs="+", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if bool(args.adb_serial) != bool(args.server_pid):
        parser.error("--adb-serial and --server-pid must be supplied together")

    sampler = AdbSampler(args.adb_serial, args.server_pid, args.sample_interval) if args.adb_serial else None
    if sampler:
        sampler.start()
    records = []
    errors = []
    try:
        for path in args.prompts:
            user = path.read_text(encoding="utf-8").strip()
            prompt = make_prompt(user, args.system)
            for run in range(1, args.runs + 1):
                try:
                    record = read_sse(args.url, args.api, args.model, prompt, args.max_tokens)
                except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                    errors.append({"case": path.stem, "run": run, "error": str(exc)})
                    print(f"request failed for {path.stem} run {run}: {exc}", flush=True)
                    break
                record.update({"case": path.stem, "run": run, "user_chars": len(user)})
                records.append(record)
                print(json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        if sampler:
            sampler.stop()

    consistency = {}
    for path in args.prompts:
        selected = [r["output_sha256"] for r in records if r["case"] == path.stem]
        consistency[path.stem] = {
            "runs": len(selected),
            "identical": len(set(selected)) <= 1,
            "distinct_outputs": len(set(selected)),
        }
    payload = {
        "url": args.url,
        "api": args.api,
        "model": args.model,
        "runs_per_prompt": args.runs,
        "max_tokens": args.max_tokens,
        "system_prompt": args.system,
        "consistency": consistency,
        "errors": errors,
        "memory_samples": sampler.samples if sampler else [],
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
