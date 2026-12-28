#!/usr/bin/env python3
"""Check that a sidecar model and the main model do not disturb each other.

Needs a node where an embedding model is resident as a sidecar next to a
generating main model (today: `--sidecar-small-max-gib`, see
docs/design/sidecar-models.md step 2). Three phases on ONE node:

  1. alone     the embedding of --texts texts while the main model is idle,
               twice (it must reproduce), and one long main-model answer.
  2. together  long main-model answers (--concurrency at a time, compared
               line by line) while the same texts are embedded in a loop.
               Every answer must be intact and every vector must match
               phase 1.
  3. after     the same embeddings once more, after the main-model load.

The sidecar shares the GPU and the process with the main model, so a fault
in their separation (a shared stream, shared scratch memory, freed buffers)
shows here as a broken answer or a changed vector, not as an error.

Usage:
  python3 tests/sidecar_isolation_check.py --url http://127.0.0.1:11434 \
      --node dgx1 --main-model RadixArk/Qwen4-35B-A3B-NVFP4 \
      --embed-model Qwen/Qwen3-Embedding-8B

Exit code 1 when an answer is broken or a vector differs.
"""

import argparse
import concurrent.futures
import json
import math
import os
import sys
import threading
import urllib.request
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import concurrent_repeat_check as repeat  # noqa: E402

PASSAGE = (
    "The harbour authority keeps a ledger of every vessel that ties up at the "
    "quay: name, flag, tonnage, cargo and the hour of arrival. "
)


def embed(args, texts: list) -> list:
    headers = {"Content-Type": "application/json"}
    if args.node:
        headers["X-Atlas-Session"] = f"sess_{args.node}-{uuid.uuid4()}"
    req = urllib.request.Request(
        args.url.rstrip("/") + "/v1/embeddings",
        json.dumps({"model": args.embed_model, "input": texts}).encode(),
        headers,
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.load(resp)["data"]
    return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]


def cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def lowest_cosine(reference: list, vectors: list) -> float:
    return min(cosine(r, v) for r, v in zip(reference, vectors))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--node", help="node name to pin the requests to (master)")
    ap.add_argument("--main-model", required=True)
    ap.add_argument("--embed-model", required=True)
    ap.add_argument("--texts", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--total", type=int, default=8, help="main-model answers in phase 2")
    ap.add_argument("--min-cosine", type=float, default=0.99999)
    args = ap.parse_args()
    args.model = args.main_model  # what concurrent_repeat_check.call reads
    nonce = uuid.uuid4().hex[:8]
    texts = [f"Entry {nonce}-{i}. {PASSAGE * (i + 1)}" for i in range(args.texts)]
    failures = 0

    # Phase 1
    reference = embed(args, texts)
    again = lowest_cosine(reference, embed(args, texts))
    alone = repeat.call(args, uuid.uuid4().int)
    print(f"alone: embeddings reproduce at cosine {again:.6f}, "
          f"main answer {'intact' if alone['intact'] else 'BROKEN'}", flush=True)
    failures += (again < args.min_cosine) + (not alone["intact"])

    # Phase 2
    stop = threading.Event()
    lows = []

    def embed_loop():
        while not stop.is_set():
            lows.append(lowest_cosine(reference, embed(args, texts)))

    worker = threading.Thread(target=embed_loop)
    worker.start()
    try:
        seeds = [uuid.uuid4().int for _ in range(args.total)]
        with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
            answers = list(pool.map(lambda s: repeat.call(args, s), seeds))
    finally:
        stop.set()
        worker.join()
    intact = sum(a["intact"] for a in answers)
    low = min(lows) if lows else float("nan")
    changed = sum(1 for c in lows if c < args.min_cosine)
    print(f"together: {intact}/{args.total} main answers intact; {len(lows)} embedding "
          f"calls, lowest cosine {low:.6f}, {changed} changed", flush=True)
    failures += (args.total - intact) + changed + (not lows)

    # Phase 3
    after = lowest_cosine(reference, embed(args, texts))
    print(f"after: embeddings at cosine {after:.6f}", flush=True)
    failures += after < args.min_cosine

    print("separation holds" if not failures else f"{failures} failure(s)", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
