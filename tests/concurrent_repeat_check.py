#!/usr/bin/env python3
"""Check that long answers survive other requests on the same node.

Sends --total requests to ONE node, --concurrency at a time. Each asks the
model to repeat 60 given lines (a prompt of about 800 tokens, an answer of
about 800) and the answer is compared line by line. A new request starts
whenever one finishes, so prompts are prefilled over several scheduler
steps while other sessions decode and retire.

This is the case that showed the slot fault of 2026-12-28: a session that
finished while another prompt was mid-prefill had a survivor's recurrent
state copied over the prefilling session's.

Usage:
  python3 tests/concurrent_repeat_check.py --url http://127.0.0.1:11434 \
      --model RadixArk/Qwen4-35B-A3B-NVFP4 --concurrency 4 --total 8

--node pins the requests to a node behind a master. Exit code 1 when an
answer is not intact.
"""

import argparse
import concurrent.futures
import json
import random
import sys
import urllib.request
import uuid

WORDS = (
    "amber basalt cedar delta ember fjord garnet harbor indigo juniper kelp "
    "lantern meadow nickel orchid pebble quartz raven saffron timber umber "
    "violet willow xenon yarrow zephyr"
).split()


def lines(seed: int) -> list:
    r = random.Random(seed)
    return [
        f"{i + 1:02d} {r.choice(WORDS)} {r.choice(WORDS)} {r.randint(1000, 9999)} {r.choice(WORDS)}"
        for i in range(60)
    ]


def call(args, seed: int) -> dict:
    want = lines(seed)
    body = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": "Repeat these 60 lines exactly, nothing else:\n" + "\n".join(want),
            }
        ],
        "max_tokens": 1500,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if args.node:
        headers["X-Atlas-Session"] = f"sess_{args.node}-{uuid.uuid4()}"
    req = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        answer = json.load(resp)
    text = answer["choices"][0]["message"].get("content") or ""
    got = [line for line in text.strip().splitlines() if line.strip()]
    first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    return {
        "intact": got == want,
        "first_bad_line": first + 1,
        "tokens": answer["usage"]["completion_tokens"],
        "finish": answer["choices"][0]["finish_reason"],
        "got": (got[first] if first < len(got) else "<missing>")[:80],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--node", help="node name to pin the requests to (master)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--total", type=int, default=8)
    args = ap.parse_args()
    seeds = [uuid.uuid4().int for _ in range(args.total)]
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(lambda s: call(args, s), seeds))
    for n, r in enumerate(results, 1):
        state = "intact" if r["intact"] else f"BROKEN at line {r['first_bad_line']}: {r['got']}"
        print(f"  {n}: {state} ({r['tokens']} tokens, {r['finish']})", flush=True)
    intact = sum(r["intact"] for r in results)
    print(f"{intact}/{args.total} intact at concurrency {args.concurrency}", flush=True)
    return 0 if intact == args.total else 1


if __name__ == "__main__":
    sys.exit(main())
