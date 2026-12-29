#!/usr/bin/env python3
"""Check stacked prefill (ATLAS_PREFILL_CODISPATCH=1) against per-stream prefill.

A prompt can only be compared once per node: its second prefill is answered
from the prefix cache and takes another path. So the check needs two nodes
with the same build and the same model loaded:

  candidate  runs with stacked prefill on (ATLAS_PREFILL_CODISPATCH=1, or
             --switch: on for this run only); gets every prompt of a
             round at the same moment, so they are prefilled together
  reference  runs without it; gets the same prompts one after the other

Each round uses fresh prompts (a nonce at the start keeps the prefix cache
cold) of different lengths. Decoding is greedy, so a healthy candidate
gives the reference's text; a stream that reads another stream's state
(the open "n >= 5" suspicion in batch_kernel/eligible.rs) gives something
else. The script reports per group size how many answers are identical and
how long the candidate took for the round, alone and together.

With --embeddings the same is done through /v1/embeddings (one call with
all texts against one call per text; vectors compared by cosine).

Usage (candidate = worker, reference = master pinned to itself):
  python3 tests/prefill_codispatch_check.py \
      --candidate http://192.168.4.56:11434 \
      --reference http://127.0.0.1:11434 --reference-node dgx1 \
      --model RadixArk/Qwen4-35B-A3B-NVFP4 --sizes 2,4,5,8
"""

import argparse
import concurrent.futures
import difflib
import json
import sys
import time
import urllib.error
import urllib.request
import uuid

FILLER = (
    "The harbour office keeps a ledger of every vessel that ties up at the "
    "quay: name, flag, tonnage, cargo and the hour of arrival. "
)


def prompt(nonce: str, index: int) -> str:
    """A prompt whose length grows with `index`, unique through `nonce`."""
    body = FILLER * (2 + 3 * index)
    return (
        f"Record {nonce}-{index}. {body}"
        f"Question {index}: name three things the ledger records, as a list."
    )


def chat(url: str, model: str, text: str, max_tokens: int, pin: str | None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if pin:
        # A session id names its node; the master sends the request there.
        headers["X-Atlas-Session"] = f"sess_{pin}-{uuid.uuid4()}"
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            answer = json.load(resp)
    except urllib.error.HTTPError as e:
        return f"<HTTP {e.code}: {e.read().decode(errors='replace')[:200]}>"
    return answer["choices"][0]["message"].get("content") or ""


def embed(url: str, model: str, texts: list, pin: str | None) -> list:
    """Embeddings of `texts` from one call (the server prefills them together)."""
    headers = {"Content-Type": "application/json"}
    if pin:
        headers["X-Atlas-Session"] = f"sess_{pin}-{uuid.uuid4()}"
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/embeddings",
        data=json.dumps({"model": model, "input": texts}).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.load(resp)["data"]
    return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]


def cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / ((sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5))


def embedding_round(args, size: int) -> dict:
    """Embeddings have no decoding: the whole call is prefill, so a stacked
    step shows directly in the time. Vectors are compared by cosine."""
    nonce = uuid.uuid4().hex[:12]
    texts = [prompt(nonce, i) for i in range(size)]
    t0 = time.monotonic()
    together = embed(args.candidate, args.model, texts, args.candidate_node)
    together_s = time.monotonic() - t0
    reference = [
        embed(args.reference, args.model, [t], args.reference_node)[0] for t in texts
    ]
    alone_nonce = uuid.uuid4().hex[:12]
    t0 = time.monotonic()
    for i in range(size):
        embed(args.candidate, args.model, [prompt(alone_nonce, i)], args.candidate_node)
    alone_s = time.monotonic() - t0
    sims = [cosine(a, b) for a, b in zip(together, reference)]
    return {
        "size": size,
        "identical": sum(s >= args.min_cosine for s in sims),
        "lowest_similarity": round(min(sims), 6),
        "together_s": round(together_s, 2),
        "alone_s": round(alone_s, 2),
        "pairs": [],
    }


def stacking(url: str, on: bool) -> dict:
    """Switch stacked prefill on the node at runtime; returns its counters."""
    req = urllib.request.Request(
        url.rstrip("/") + "/admin/prefill-stacking",
        data=json.dumps({"enabled": on}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def one_round(args, size: int) -> dict:
    nonce = uuid.uuid4().hex[:12]
    prompts = [prompt(nonce, i) for i in range(size)]

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=size) as pool:
        together = list(
            pool.map(
                lambda p: chat(args.candidate, args.model, p, args.max_tokens, args.candidate_node),
                prompts,
            )
        )
    together_s = time.monotonic() - t0

    reference = [
        chat(args.reference, args.model, p, args.max_tokens, args.reference_node)
        for p in prompts
    ]

    # The candidate alone, on fresh prompts of the same lengths: what the
    # same work costs without stacking.
    alone_nonce = uuid.uuid4().hex[:12]
    t0 = time.monotonic()
    for i in range(size):
        chat(
            args.candidate, args.model, prompt(alone_nonce, i), args.max_tokens,
            args.candidate_node,
        )
    alone_s = time.monotonic() - t0

    identical = sum(a == b for a, b in zip(together, reference))
    worst = min(
        (difflib.SequenceMatcher(None, a, b).ratio() for a, b in zip(together, reference)),
        default=1.0,
    )
    return {
        "size": size,
        "identical": identical,
        "lowest_similarity": round(worst, 4),
        "together_s": round(together_s, 2),
        "alone_s": round(alone_s, 2),
        "pairs": [
            {"candidate": a, "reference": b}
            for a, b in zip(together, reference)
            if a != b
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True, help="node with co-dispatch on")
    ap.add_argument("--reference", required=True, help="node without it")
    ap.add_argument("--reference-node", help="node name to pin the reference to (master)")
    ap.add_argument("--candidate-node", help="node name to pin the candidate to (master)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", default="2,4,5,8", help="prompts sent together")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--embeddings", action="store_true",
                    help="check /v1/embeddings instead of chat completions")
    ap.add_argument("--min-cosine", type=float, default=0.999,
                    help="with --embeddings: a vector below this differs")
    ap.add_argument("--switch", action="store_true",
                    help="turn stacked prefill on at the candidate for the run "
                         "and off again afterwards (POST /admin/prefill-stacking)")
    ap.add_argument("--save", help="write every differing pair to this file")
    args = ap.parse_args()

    differing = 0
    report = []
    if args.switch:
        print("counters before:", stacking(args.candidate, True), flush=True)
    try:
        differing = run(args, report)
    finally:
        if args.switch:
            print("counters after:", stacking(args.candidate, False), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(report, f, indent=1)
    print(f"{differing} answer(s) differ from the reference", flush=True)
    return 1 if differing else 0


def run(args, report: list) -> int:
    differing = 0
    for size in (int(s) for s in args.sizes.split(",")):
        for _ in range(args.rounds):
            r = embedding_round(args, size) if args.embeddings else one_round(args, size)
            report.append(r)
            differing += r["size"] - r["identical"]
            print(
                f"{r['size']} together: {r['identical']}/{r['size']} identical, "
                f"lowest similarity {r['lowest_similarity']}, "
                f"together {r['together_s']} s, alone {r['alone_s']} s",
                flush=True,
            )
    return differing


if __name__ == "__main__":
    sys.exit(main())
