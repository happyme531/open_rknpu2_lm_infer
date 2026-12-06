# RK3562 quality and context repeatability sample

These prompts are a small smoke/stability set for Qwen2.5-0.5B-Instruct on
RK3562. They cover a short factual question and progressively longer traffic
summarization/recall inputs. They are not a scored benchmark and do not replace
human review or a larger task-specific evaluation set.

`../rk3562_quality_stability.py` sends each prompt serially, records the exact
serialized-prompt and output hashes, first SSE chunk/total time, full response,
and optional process RSS/system `MemAvailable` samples via adb. It does not
start or stop a model server. Keep only one inference server active on the
board; do not run this while the product LLM is using the NPU.

Example after forwarding an already-running open-engine server to the host:

```sh
adb -s DEVICE_SERIAL forward tcp:18080 tcp:8080
python3 tests/board/rk3562_quality_stability.py \
  --url http://127.0.0.1:18080 --api completion --runs 3 --max-tokens 128 \
  --adb-serial DEVICE_SERIAL --server-pid BOARD_SERVER_PID \
  --output /tmp/rk3562-open-quality.json \
  tests/board/fixtures/rk3562-quality/*.txt
```

For a chat endpoint, use `--api chat`. The RKLLM comparison shim used during
the 2026-12-06 experiment had an empty built-in chat template, `keep_history=0`,
model parameters `top_k=1` and `temperature=0`, and a fixed 128-token inference
budget. It ignored the request's `max_tokens`; use 128 for a matched output
budget with that shim. Its repeated-long-prompt behavior must be checked before
using cached-repeat latency as a cold-prefill result.

Generated responses, logs, model files, and board-specific paths do not belong
in the source repository. Store those in a local test-artifact directory.
