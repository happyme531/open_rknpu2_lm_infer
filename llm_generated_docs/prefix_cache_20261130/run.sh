#!/usr/bin/env bash
set -euo pipefail

phase=${1:?usage: run.sh prepare|build|test-build|clippy|native|lib|exact|history|suite|benchmark|cold-recheck [dense|hybrid]}
model_name=${2:-}
model_root=${PREFIX_BOARD_MODEL_ROOT:-"$HOME/mnt/3090x4/llm/w4a8_quant"}
archive=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$archive" rev-parse --show-toplevel)
revision=3e3e20a7cd0a6dcc435357d5f0b192c50f44dfa7
native_revision=60e546aa01d62cc6f187721f0ec67b2da44ca7fb
work=$(realpath -m "${PREFIX_BOARD_WORK_DIR:-$HOME/prefix-cache-20261130}/$revision")
reports=$(realpath -m "${PREFIX_BOARD_REPORT_DIR:-$root/results/prefix_cache_20261130}")
src="$work/source"
mkdir -p "$work" "$reports"

# The bundles contain the historical changes since the public base commits.
# Import into independent repositories, including native, leaving the caller's
# worktree and its gitlink alone. A shallow checkout may lack a base object.
unpack_repo() {
    local dir=$1 source=$2 url=$3 base=$4 bundle=$5 rev=$6
    git init -q "$dir"
    if ! git -C "$source" cat-file -e "$base^{commit}" 2>/dev/null; then source=$url; fi
    git -C "$dir" fetch -q --depth=1 "$source" "$base:refs/heads/base"
    git -C "$dir" fetch -q "$archive/$bundle.bundle" refs/heads/snapshot
    git -C "$dir" checkout -q --detach "$rev"
}
if [[ ! -d "$src" ]]; then
    (
        tmp=$(mktemp -d "$work/source.XXXXXX")
        trap 'rm -rf -- "$tmp"' EXIT
        unpack_repo "$tmp" "$root" https://github.com/happyme531/open_rknpu2_lm_infer.git \
            ebdc09671a3bce1fb19e638e9435d6188a947192 service "$revision"
        unpack_repo "$tmp/native/rk_npu_matmul" "$root/native/rk_npu_matmul" \
            https://github.com/happyme531/rknpu2_matmul_open.git \
            b5133bb0ec6e630bc1a8688701e517d43c785a9b native "$native_revision"
        mv -T "$tmp" "$src"
    )
fi
cd "$src"
[[ $(git rev-parse HEAD) == "$revision" && $(git -C native/rk_npu_matmul rev-parse HEAD) == "$native_revision" ]]
git diff --quiet HEAD -- src tests scripts build.rs Cargo.toml Cargo.lock native
git -C native/rk_npu_matmul diff --quiet HEAD
export CARGO_TARGET_DIR="$work/target"
binary="$CARGO_TARGET_DIR/release/open_rknpu2_lm_infer"
label="$phase${model_name:+-$model_name}"
if [[ "$phase" == history && "${RKNPU_BATCH_CPU_GDN:-0}" == 1 ]]; then
    label="$label-cpu"
fi
trap 'printf "%s\n" "$?" > "$reports/$label.exit"' EXIT

if [[ "$model_name" == dense ]]; then
    model="$model_root/Qwen3-4B-W4A8-Mixed-LMHeadW8"
elif [[ "$model_name" == hybrid ]]; then
    model="$model_root/transfer/qwen35/models/C7"
fi

case "$phase" in
    prepare) printf '%s\n' "$src" ;;
    build|test-build)
        {
            date --iso-8601=seconds
            hostname
            uname -srmo
            rustc -Vv
            git rev-parse HEAD
            git status --porcelain
            git -C native/rk_npu_matmul rev-parse HEAD
            git -C native/rk_npu_matmul status --porcelain
        } > "$reports/source-$phase.txt"
        if [[ "$phase" == build ]]; then
            cargo build --release --locked -j 5
        fi
        cargo test --release --locked -j 5 --lib --no-run --message-format=json \
            > "$reports/test-build.jsonl"
        test_binary=$(python3 - "$reports/test-build.jsonl" <<'PY'
import json
from pathlib import Path
import sys

artifacts = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
paths = [e["executable"] for e in artifacts
         if e["reason"] == "compiler-artifact" and e["profile"]["test"]
         and e.get("executable")]
assert len(paths) == 1, paths
print(paths[0])
PY
        )
        {
            if [[ "$phase" == build ]]; then
                printf 'service_binary=%s\n' "$binary"
            fi
            printf 'test_binary=%s\n' "$test_binary"
        } >> "$reports/source-$phase.txt"
        printf '%s\n' "$test_binary" > "$work/lib-test-path"
        ;;
    clippy)
        failed=0
        cargo clippy --all-targets --release --locked -j 5 -- -D warnings || failed=1
        for features in model-qwen3 model-llama model-granite model-qwen35 model-minicpmv47 model-ling3tiny model-ling3tiny,model-qwen3; do
            printf '\n=== %s ===\n' "$features"
            cargo clippy --all-targets --release --locked -j 5 --no-default-features \
                --features "$features" -- -D warnings || failed=1
        done
        exit "$failed"
        ;;
    native)
        cmake -S native/rk_npu_matmul -B "$work/native" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
        cmake --build "$work/native" --target test_attention_f16_causal test_attention_f16_pipeline -j 4
        python3 scripts/run_board.py --report "$reports/native-clocks.json" --timeout 180 -- \
            bash -c '"$1"/test_attention_f16_causal --board && "$1"/test_attention_f16_pipeline --board' \
            bash "$work/native"
        ;;
    lib)
        "$(cat "$work/lib-test-path")" --test-threads 4
        ;;
    exact)
        python3 scripts/run_board.py --report "$reports/$label-clocks.json" --timeout 300 -- \
            env RKNPU_BATCH_MODEL="${model:?select dense or hybrid}" \
            "$(cat "$work/lib-test-path")" --ignored --nocapture \
            pooled_prefix_logits_match_identical_cold_steps
        ;;
    history)
        python3 scripts/run_board.py --report "$reports/$label-clocks.json" --timeout 300 -- \
            env RKNPU_BATCH_MODEL="${model:?select dense or hybrid}" \
            RKNPU_BATCH_CPU_GDN="${RKNPU_BATCH_CPU_GDN:-0}" \
            "$(cat "$work/lib-test-path")" --ignored --nocapture \
            retained_decode_logits_match_identical_cold_steps > "$reports/$label.log" 2>&1
        python3 - "$reports/$label.log" > "$reports/$label-reference.json" <<'PY'
import json
from pathlib import Path
import sys

tag = "retained_history_reference="
results = [json.loads(line.removeprefix(tag)) for line in Path(sys.argv[1]).read_text().splitlines()
           if line.startswith(tag)]
assert len(results) == 1, results
print(json.dumps(results[0], indent=2))
PY
        ;;
    cold-recheck)
        python3 scripts/run_board.py --report "$reports/benchmark-dense-cold-recheck-clocks.json" --timeout 720 -- \
            python3 tests/tools/batch_prefix_sse.py cold-recheck --widths 4 --repetitions 4 --port 18931 \
            --binary "$binary" --model "${model:?select dense}" --report "$reports/benchmark-dense-cold-recheck.json"
        ;;
    suite|benchmark)
        width_args=(--widths 2 4)
        args=()
        if [[ "$phase" == benchmark ]]; then
            args=(--repetitions "${PREFIX_BOARD_REPETITIONS:-4}")
            if [[ "${PREFIX_BOARD_SINGLE_ORDER:-1}" == 1 ]]; then
                args+=(--single-order)
            fi
        elif [[ "$model_name" == hybrid ]]; then
            reference="$reports/history-hybrid-reference.json"
            if [[ ! -r "$reference" || ! -s "$reference" ]]; then
                printf 'C7 suite requires a same-trajectory reference at %s.\n' "$reference" >&2
                printf 'Run bash %q history hybrid with the same build and report directories first.\n' "$0" >&2
                exit 2
            fi
            args+=(--host-pressure --history-reference "$reference")
        fi
        python3 scripts/run_board.py --report "$reports/$label-clocks.json" --timeout 1800 -- \
            python3 tests/tools/batch_prefix_sse.py "$phase" --binary "$binary" \
            --model "${model:?select dense or hybrid}" --report "$reports/$label.json" \
            --port 18931 "${width_args[@]}" "${args[@]}"
        ;;
    *)
        exit 2
        ;;
esac
