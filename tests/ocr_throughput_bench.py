#!/usr/bin/env python3
"""OCR throughput benchmark for Chandra on a live `spark serve`.

Sends the Chandra model-card sample pages (shipped in the HF snapshot)
through /v1/ocr with a fixed number of requests in flight and reports
pages per second, the per-page wall time and the output tokens. With
--save the page texts are stored; with --compare a later run is checked
against such a file, so a faster server configuration can be shown to
produce the same pages (see `compare` for what "the same" means).

The server changes models only on POST /admin/models/switch; the script
switches to the OCR model first (a server without that endpoint loads the
model with the first request).

Usage:
  python3 tests/ocr_throughput_bench.py --url http://127.0.0.1:11434 \
      --concurrency 1,2,4,8 --pages 24 --save /tmp/base.json
  python3 tests/ocr_throughput_bench.py --concurrency 4 --pages 24 \
      --compare /tmp/base.json
"""

import argparse
import base64
import concurrent.futures
import difflib
import glob
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

MODEL = "datalab-to/chandra-ocr-2"
# handwritten_form.png of the snapshot is left out on purpose: under greedy
# decoding it runs into a repetition until the token limit (10 000+ tokens),
# which measures the limit, not the throughput. Add it with --samples.
SAMPLES = ["bench.png", "multilingual.png"]


def snapshot_dir() -> str:
    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/models--datalab-to--chandra-ocr-2/snapshots/*"
    )
    dirs = sorted(glob.glob(pattern))
    if not dirs:
        sys.exit("chandra-ocr-2 snapshot not found in the HF cache")
    return dirs[-1]


def post(url: str, body: dict, token: str, timeout: int):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(text)
        except ValueError:
            return e.code, {"raw": text[:400]}


def switch_to_ocr(args) -> None:
    status, body = post(
        f"{args.url}/admin/models/switch", {"model": MODEL}, args.token, 1800
    )
    if status == 200:
        print(f"switched to {MODEL}: concurrency={body.get('concurrency')}")
    elif status in (404, 405):
        print("no switch endpoint on this server; the first request loads the model")
    else:
        sys.exit(f"switch to {MODEL} failed: {status} {body}")


def one_page(args, name: str, image_b64: str) -> dict:
    t0 = time.time()
    status, body = post(
        f"{args.url}/v1/ocr",
        {"model": MODEL, "image": image_b64},
        args.token,
        args.timeout,
    )
    wall = time.time() - t0
    if status != 200:
        return {"name": name, "ok": False, "wall_s": wall, "error": str(body)[:300]}
    page = body["pages"][0]
    usage = body.get("usage") or {}
    return {
        "name": name,
        "ok": True,
        "wall_s": wall,
        "markdown": page["markdown"],
        "retries": page.get("retries", 0),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
    }


def run_level(args, images: dict, concurrency: int) -> dict:
    names = [args.samples[i % len(args.samples)] for i in range(args.pages)]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda n: one_page(args, n, images[n]), names))
    wall = time.time() - t0
    ok = [r for r in results if r["ok"]]
    walls = sorted(r["wall_s"] for r in ok)
    tokens = [r["completion_tokens"] for r in ok if r["completion_tokens"]]
    summary = {
        "concurrency": concurrency,
        "pages": len(results),
        "failed": len(results) - len(ok),
        "wall_s": round(wall, 2),
        "pages_per_s": round(len(ok) / wall, 4) if wall > 0 else 0.0,
        "page_wall_p50_s": round(statistics.median(walls), 2) if walls else None,
        "page_wall_max_s": round(walls[-1], 2) if walls else None,
        "output_tokens": sum(tokens) if tokens else None,
        "output_tok_per_s": round(sum(tokens) / wall, 1) if tokens else None,
        "retries": sum(r["retries"] for r in ok),
    }
    print(json.dumps(summary), flush=True)
    for r in results:
        if not r["ok"]:
            print(f"  FAILED {r['name']}: {r['error']}")
    return {"summary": summary, "results": results}


def compare(reference: dict, level: dict, min_similarity: float) -> int:
    """Each page against the reference texts of the same sample; returns the
    number of pages below `min_similarity`.

    Not every page of a healthy server is identical: the transcription is,
    but the free-text description of a figure differs in wording between a
    page decoded alone and one decoded in a batch (measured 2026-12-25 on the
    eager path: similarity down to 0.85). So a page counts as good when it
    is close to any text the reference run produced for that sample; a
    broken decode path gives text that is close to none of them.
    """
    variants = {}
    for lvl in reference["levels"]:
        for r in lvl["results"]:
            if r["ok"]:
                variants.setdefault(r["name"], set()).add(r["markdown"])
    identical = bad = total = 0
    worst = 1.0
    for r in level["results"]:
        if not r["ok"] or r["name"] not in variants:
            continue
        total += 1
        if r["markdown"] in variants[r["name"]]:
            identical += 1
            continue
        best = max(
            difflib.SequenceMatcher(None, v, r["markdown"]).ratio()
            for v in variants[r["name"]]
        )
        worst = min(worst, best)
        if best < min_similarity:
            bad += 1
    print(
        f"  compare c={level['summary']['concurrency']}: {identical}/{total} pages "
        f"identical to a reference text, lowest similarity of the others "
        f"{worst:.4f}, {bad} below {min_similarity}",
        flush=True,
    )
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--token", default=os.environ.get("ATLAS_TOKEN", ""))
    ap.add_argument("--concurrency", default="1,2,4,8",
                    help="comma-separated numbers of requests in flight")
    ap.add_argument("--pages", type=int, default=24, help="pages per level")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--samples", default=",".join(SAMPLES),
                    help="comma-separated image files of the model snapshot")
    ap.add_argument("--save", help="write all results (with page texts) here")
    ap.add_argument("--compare", help="results file of an earlier run")
    ap.add_argument("--min-similarity", type=float, default=0.8,
                    help="with --compare: a page below this fails the run")
    args = ap.parse_args()

    args.samples = [s for s in args.samples.split(",") if s.strip()]
    d = snapshot_dir()
    images = {
        n: base64.b64encode(open(os.path.join(d, n), "rb").read()).decode()
        for n in args.samples
    }
    switch_to_ocr(args)
    # One page first: model load, graph capture and caches are not part of
    # the measurement.
    warm = one_page(args, args.samples[0], images[args.samples[0]])
    if not warm["ok"]:
        sys.exit(f"warm-up page failed: {warm['error']}")

    reference = json.load(open(args.compare)) if args.compare else None
    levels = []
    differing = 0
    for c in [int(x) for x in args.concurrency.split(",") if x.strip()]:
        level = run_level(args, images, c)
        levels.append(level)
        if reference:
            differing += compare(reference, level, args.min_similarity)
    if args.save:
        with open(args.save, "w") as f:
            json.dump({"url": args.url, "levels": levels}, f)
        print(f"saved to {args.save}")
    failed = sum(lvl["summary"]["failed"] for lvl in levels)
    return 1 if failed or differing else 0


if __name__ == "__main__":
    sys.exit(main())
