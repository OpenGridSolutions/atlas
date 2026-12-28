#!/usr/bin/env python3
"""Check that a request's answer does not depend on who else is running.

Sends one request per entry of --delays to ONE node, each started that many
seconds after the first, so later ones join sessions that are already
decoding. Then sends every request again alone and compares: greedy
decoding must give the same text both times.

This is the case the simultaneous start does not cover: requests that
arrive in the same scheduler step are prefilled before any of them decodes;
a request that arrives later is prefilled between the others' decode steps.

Usage:
  python3 tests/concurrent_join_check.py --url http://127.0.0.1:11434 \
      --model RadixArk/Qwen4-35B-A3B-NVFP4 --delays 0,0,0 --rounds 5

--node pins the requests to a node behind a master (session id of that
node). Exit code 1 when an answer differs.
"""

import argparse
import json
import sys
import threading
import time
import urllib.request
import uuid


def ask(args, index: int, nonce: str) -> str:
    first = index * 100 + 1
    body = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": f"[{nonce}] Count from {first} to {first + 39}, "
                "one number per line, nothing else.",
            }
        ],
        "max_tokens": args.max_tokens,
        "temperature": 0,
    }
    if args.no_speculation:
        body["speculative"] = False
    headers = {"Content-Type": "application/json"}
    if args.node:
        headers["X-Atlas-Session"] = f"sess_{args.node}-{uuid.uuid4()}"
    req = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        message = json.load(resp)["choices"][0]["message"]
    return (message.get("reasoning_content") or "") + "\n##\n" + (message.get("content") or "")


def one_round(args, delays: list) -> int:
    # A nonce per request: nothing of one prompt is in the cache for another.
    nonces = [uuid.uuid4().hex[:8] for _ in delays]
    together = {}

    def run(i: int, delay: float) -> None:
        time.sleep(delay)
        together[i] = ask(args, i + 1, nonces[i])

    threads = [threading.Thread(target=run, args=(i, d)) for i, d in enumerate(delays)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    differing = 0
    for i, delay in enumerate(delays):
        alone = ask(args, i + 1, nonces[i])
        same = together[i] == alone
        differing += not same
        shown = "" if same else "  " + together[i][:100].replace("\n", "|")
        print(f"  start +{delay}s: {'same' if same else 'DIFFERS'}{shown}", flush=True)
    return differing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--node", help="node name to pin the requests to (master)")
    ap.add_argument("--delays", default="0,0,0", help="start offsets in seconds")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--no-speculation", action="store_true",
                    help='send "speculative": false (no draft head for these requests)')
    args = ap.parse_args()
    delays = [float(x) for x in args.delays.split(",")]
    differing = 0
    for n in range(args.rounds):
        print(f"round {n + 1}:", flush=True)
        differing += one_round(args, delays)
    print(f"{differing} answer(s) differ from the same request alone", flush=True)
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
