#!/usr/bin/env python3
"""Compare single-slot and continuous-batch vision, including image prefix reuse."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import signal
import socket
import subprocess
import time
import urllib.request

from vision_support import arguments, command, environment


@contextmanager
def serve(args, parallel):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = command(args) + ["--attention-tile", "256"]
    if args.expert_storage:
        cmd += ["--expert-storage", args.expert_storage]
    if args.expert_store:
        cmd += ["--expert-store", str(args.expert_store)]
    cmd += ["serve", "--host", "127.0.0.1", "--port", str(port), "--parallel", str(parallel)]
    if parallel > 1:
        cmd += ["--kv-pool-tokens", "4096"]
    with (args.output / f"server-{parallel}.log").open("w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=environment())
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        base = f"http://127.0.0.1:{port}"

        def request(path, body=None):
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
            try:
                with opener.open(req, timeout=600) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as error:
                raise RuntimeError(error.read().decode()) from error

        try:
            deadline = time.monotonic() + 600
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"server exited with code {server.returncode}")
                try:
                    if request("/health")["status"] == "ok":
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.25)
            yield request
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    args = arguments(__doc__, photos_required=False, batch=True)
    image = args.image
    mime = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
    url = f"data:{mime};base64," + base64.b64encode(image.read_bytes()).decode()
    # Place complete pages after all image rows so cache reuse can skip ViT.
    prompt = " Reference context." * 140 + " " + args.question
    visual = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": prompt},
    ]}]
    plain = [{"role": "user", "content": "What is the capital of France? Answer briefly."}]
    report = {}

    def generate(request, messages):
        model = request("/v1/models")["data"][0]["id"]
        response = request("/v1/chat/completions", {
            "model": model, "messages": messages, "temperature": 0, "max_tokens": args.max_tokens,
            "enable_thinking": False,
        })
        return {"text": response["choices"][0]["message"]["content"], "usage": response["usage"]}

    def save():
        (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    with serve(args, 1) as request:
        report["single"] = [generate(request, visual), generate(request, plain)]
        save()
    for parallel in args.parallel:
        with serve(args, parallel) as request:
            with ThreadPoolExecutor(2) as pool:
                pair = [pool.submit(generate, request, m) for m in (visual, plain)]
                initial = [f.result() for f in pair]
            before = request("/health")
            repeated = generate(request, visual)
            after = request("/health")
            report[str(parallel)] = dict(initial=initial, repeated=repeated, before=before, after=after)
            save()
            assert repeated["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
            assert before["batch"]["vision_ms"] > 0
            assert before["batch"]["vision_ms"] == after["batch"]["vision_ms"]
            assert [r["text"] for r in initial] == [r["text"] for r in report["single"]]
            assert repeated["text"] == initial[0]["text"] and repeated["text"].strip()
            assert all(word.lower() in repeated["text"].lower() for word in args.expect)


if __name__ == "__main__":
    main()
