#!/usr/bin/env bash
# Full test cycle inside the dev container: cleanup -> build -> serve.
# Keep this in the repo (bind-mounted at /workspace) so flags stay editable
# without rebuilding the image. Run it AFTER `podman exec -it atlas-gb10-dev bash`.
set -euo pipefail

BIN="${ATLAS_BIN:-/build/target/release/spark}"
# No positional MODEL by default: the server boots the first
# ATLAS_PRESEED_GENERATIVE entry (arena + lazy-load serve the rest).
# Set ATLAS_MODEL to pin a specific boot model.
MODEL="${ATLAS_MODEL:-}"

echo "==> [1/3] cleanup: stopping any running spark & freeing GPU memory ..."
# Terminate a previous server so it releases its VRAM before we rebuild/rerun.
pkill -TERM -f "${BIN} serve" 2>/dev/null || true
for _ in $(seq 1 10); do
    pgrep -f "${BIN} serve" >/dev/null 2>&1 || break
    sleep 1
done
pkill -KILL -f "${BIN} serve" 2>/dev/null || true
sleep 1
echo "    GPU memory after cleanup (used, free):"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>/dev/null || true

echo "==> [2/3] building spark-server (release) ..."
cargo build --release -p spark-server
# Confirm the cache is doing its job.
command -v sccache >/dev/null 2>&1 && sccache --show-stats || true

echo "==> [3/3] serving ${MODEL} for testing ..."
# GB10 unified memory: cudaMemGetInfo cannot see reclaimable UVM pages from a
# previous run, so the loader's OOM pre-flight false-negatives after a restart.
# Safety nets that remain: the per-shard OOM guard (unconditional per shard
# since the Task 0b fix) and the per-tensor UVM-fallback allocation.
export ATLAS_SKIP_OOM_PREFLIGHT=1
# Plan.md H.2: route the bf16 dense prefill GEMMs (QKV/FFN/o_proj on the
# embedder/reranker/TranslateGemma targets) through cuBLASLt — measured
# ~59 TFLOP/s vs 20-48 for the in-tree pipelined kernel at those shapes.
# Unset to fall back to the hand-written kernels.
export ATLAS_CUBLAS_GEMM=1
# Phase K bridge for containers created before the categorized preseed
# vars landed in the container env (.devpod/atlas-gb10.env): the removed
# flat var must not leak into the server (it hard-fails on it), and the
# category vars get these defaults when the container env lacks them.
# Values from .devpod/atlas-gb10.env win.
unset ATLAS_PRESEED_MODELS
export ATLAS_PRESEED_GENERATIVE="${ATLAS_PRESEED_GENERATIVE:-[
  \"nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4\",
  \"vincentzed-hf/Qwen3-Coder-Next-NVFP4\",
  \"Qwen/Qwen3-VL-30B-A3B-Instruct-FP8\",
  \"nvidia/Qwen3.8-Flash-Next-FP4-Local\",
  \"RadixArk/Qwen4-35B-A3B-NVFP4\"
]}"
export ATLAS_PRESEED_EMBED="${ATLAS_PRESEED_EMBED:-[
  \"Qwen/Qwen3-Embedding-8B\",
  \"Qwen/Qwen3-VL-Embedding-8B\"
]}"
export ATLAS_PRESEED_RERANK="${ATLAS_PRESEED_RERANK:-[
  \"Qwen/Qwen3-Reranker-8B\",
  \"Qwen/Qwen3-VL-Reranker-8B\"
]}"
export ATLAS_PRESEED_TRANSCRIBE="${ATLAS_PRESEED_TRANSCRIBE:-[\"openai/whisper-large-v3\"]}"
export ATLAS_PRESEED_TRANSLATE="${ATLAS_PRESEED_TRANSLATE:-[\"google/translategemma-12b-it\"]}"
export ATLAS_PRESEED_OCR="${ATLAS_PRESEED_OCR:-[\"datalab-to/chandra-ocr-2\"]}"
export ATLAS_PRESEED_IMAGE="${ATLAS_PRESEED_IMAGE:-[\"Qwen/Qwen-Image-2.1\"]}"
# Retired checkpoint (2026-07-12, Plan.md Q): ig1's NVFP4 quant has a
# defective vision encoder — container envs created before the swap still
# list it; substitute the official FP8 release until the container is
# recreated from the updated .devpod/atlas-gb10.env.
export ATLAS_PRESEED_GENERATIVE="${ATLAS_PRESEED_GENERATIVE//ig1\/Qwen3-VL-30B-A3B-Instruct-NVFP4/Qwen\/Qwen3-VL-30B-A3B-Instruct-FP8}"
LOG="/workspace/logs/serve-$(date +%Y%m%d-%H%M%S).log"
echo "==> logging to ${LOG}"

MODEL_ARG=()
[[ -n "${MODEL}" ]] && MODEL_ARG=("${MODEL}")
# Context window: not set here. Each model's MODEL.toml names how many
# sessions stay warm ([serving] sessions) and the server splits the KV pool
# evenly across them. ATLAS_MAX_SEQ_LEN pins a fixed window instead - for
# test runs only.
SEQ_ARGS=()
[[ -n "${ATLAS_MAX_SEQ_LEN:-}" ]] && SEQ_ARGS=(--max-seq-len "${ATLAS_MAX_SEQ_LEN}")
# NVMe KV tier: always on. Only one model is in memory at a time, so this
# store is what carries sessions across a model switch.
NVME_CACHE_DIR="${ATLAS_NVME_CACHE_DIR:?set ATLAS_NVME_CACHE_DIR (.devpod/atlas-gb10.env) to the NVMe session store directory}"
# ATLAS_SERVE_EXTRA_ARGS: additional serve flags, e.g.
#   ATLAS_SERVE_EXTRA_ARGS="--kv-pool-gb 1"
# shellcheck disable=SC2206 — word-splitting of the extra args is intended.
EXTRA_ARGS=(${ATLAS_SERVE_EXTRA_ARGS:-})
# ATLAS_NTFY_TOPIC: pushes anomalies from inside the server (--ntfy-topic)
# AND a "server exited" message from here when the process ends with a
# non-zero status (a hard kill or abort cannot report itself).
NTFY_ARGS=()
[[ -n "${ATLAS_NTFY_TOPIC:-}" ]] && NTFY_ARGS=(--ntfy-topic "${ATLAS_NTFY_TOPIC}")
[[ -n "${ATLAS_EVENT_DB:-}" ]] && NTFY_ARGS+=(--event-db "${ATLAS_EVENT_DB}")
# Prefill pacing: while a prompt is read in, running sessions wait at most
# ATLAS_PREFILL_MAX_PAUSE_MS per step and keep ATLAS_PREFILL_DECODE_SHARE
# percent of the GPU time. Unset or 0 = off (fixed prefill chunks).
PACE_ARGS=()
[[ -n "${ATLAS_PREFILL_MAX_PAUSE_MS:-}" ]] && PACE_ARGS=(--prefill-max-pause-ms "${ATLAS_PREFILL_MAX_PAUSE_MS}")
[[ -n "${ATLAS_PREFILL_DECODE_SHARE:-}" ]] && PACE_ARGS+=(--prefill-decode-share "${ATLAS_PREFILL_DECODE_SHARE}")
# Cluster role (docs/design/cluster-master.md). ATLAS_NODE_NAME names this
# machine in ids, logs and notifications - the container hostname is a
# container id. ATLAS_ROLE is single, worker or master; a master also
# needs ATLAS_PEERS="name=http://ip:11434,...", the other nodes.
# These differ per machine and come from .devpod/host.env (not in git),
# read here on every start; a value already in the environment wins.
HOST_ENV="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.devpod/host.env"
if [[ -r "${HOST_ENV}" ]]; then
    # ATLAS_PREFILL_CODISPATCH=1 prefills prompts that arrive together in one
    # stacked forward; off unless set, and set per machine until
    # tests/prefill_codispatch_check.py has compared it on the GPU.
    for key in ATLAS_NODE_NAME ATLAS_ROLE ATLAS_PEERS ATLAS_PREFILL_CODISPATCH; do
        if [[ -z "${!key:-}" ]]; then
            value="$(sed -n "s/^${key}=//p" "${HOST_ENV}" | tail -n 1)"
            [[ -n "${value}" ]] && export "${key}=${value}"
        fi
    done
fi
NODE_NAME="${ATLAS_NODE_NAME:?set ATLAS_NODE_NAME (.devpod/host.env) to the name of this machine, e.g. dgx1}"
ROLE="${ATLAS_ROLE:?set ATLAS_ROLE (.devpod/host.env) to single, worker or master}"
CLUSTER_ARGS=(--role "${ROLE}" --node-name "${NODE_NAME}")
[[ -n "${ATLAS_PEERS:-}" ]] && CLUSTER_ARGS+=(--peers "${ATLAS_PEERS}")
set +e
"${BIN}" serve "${MODEL_ARG[@]}" \
    --bind 0.0.0.0 \
    --port 11434 \
    "${SEQ_ARGS[@]}" \
    --max-batch-size 4 \
    --nvme-cache-dir "${NVME_CACHE_DIR}" \
    --swap-space-gb 32 \
    --gpu-memory-utilization 0.90 \
    --kv-high-precision-layers 3 \
    --scheduling-policy slai \
    --enable-prefix-caching \
    "${CLUSTER_ARGS[@]}" \
    "${NTFY_ARGS[@]}" \
    "${PACE_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "${LOG}"
STATUS=${PIPESTATUS[0]}
if [[ "${STATUS}" -ne 0 && -n "${ATLAS_NTFY_TOPIC:-}" ]]; then
    curl -s -m 10 -H "Title: Atlas ${NODE_NAME}: server exited" -H "Priority: 5" \
        -H "Tags: rotating_light" \
        -d "spark serve exited with status ${STATUS}; last log: ${LOG}" \
        "${ATLAS_NTFY_URL:-https://ntfy.sh}/${ATLAS_NTFY_TOPIC}" >/dev/null || true
fi
exit "${STATUS}"
