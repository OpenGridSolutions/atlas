#!/usr/bin/env python3
"""Check the sidecars of a main model on ONE node (docs/design/sidecar-models.md).

What the script does, in order:

  1. reference   every sidecar model loaded as the ONLY model
                 (`"role": "main"`): its answers to a fixed workload are the
                 reference. Skipped with --no-reference (then the sidecar's
                 answers are only compared with themselves under load).
  2. mode        the main model is switched in WITH sidecars; its KV pool
                 must be smaller than without.
  3. per sidecar the sidecar is switched in next to the main model, then
                   a. its workload alone        -> equals the reference
                   b. its workload in a loop while the main model answers
                      long requests              -> main answers intact,
                                                    sidecar answers unchanged
                   c. a request for ANOTHER sidecar model -> 409
  4. memory      after the last sidecar is switched out by a plain main
                 switch, free memory is back where the mode started (nothing
                 of a sidecar stays allocated).
  5. no mode     the main model WITHOUT sidecars: its health reports no
                 sidecar, and a request for a sidecar model gets 409.

Workloads: OCR of the Chandra sample pages (/v1/ocr), embeddings of fixed
passages (/v1/embeddings), rerank of fixed documents (/v1/rerank), one
transcription (/v1/audio/transcriptions).

Usage (single node, e.g. a lab instance):
  python3 tests/sidecar_switch_check.py --url http://127.0.0.1:11500 \
      --main-model RadixArk/Qwen4-35B-A3B-NVFP4 \
      --sidecars datalab-to/chandra-ocr-2,Qwen/Qwen3-Embedding-8B,Qwen/Qwen3-Reranker-8B,openai/whisper-large-v3

Exit code 1 when a check fails.
"""

import argparse
import base64
import concurrent.futures
import difflib
import glob
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import concurrent_repeat_check as repeat  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "..", "test_data", "whisper_jfk.wav")
PASSAGES = [
    "The harbour authority keeps a ledger of every vessel that ties up at the quay.",
    "Name, flag, tonnage, cargo and the hour of arrival are written down for each ship.",
    "A pilot boards the larger ships two miles out and brings them past the breakwater.",
    "In winter the ledger thins out; the ice closes the northern channel for weeks.",
]
QUERY = "Who brings the larger ships into the harbour?"


def http(url: str, data: bytes | None, content_type: str = "application/json", timeout: int = 1800):
    req = urllib.request.Request(url, data, {"Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(text)
        except ValueError:
            return e.code, {"raw": text[:300]}


def post(base: str, path: str, body: dict):
    return http(base + path, json.dumps(body).encode())


def switch(base: str, body: dict) -> dict:
    status, answer = post(base, "/admin/models/switch", body)
    if status != 200 or not answer.get("ok"):
        raise SystemExit(f"switch {body} failed: {status} {answer}")
    # The node reports ready a moment after the switch answered.
    for _ in range(100):
        if http(base + "/health", None)[1].get("status") == "ready":
            break
        time.sleep(0.3)
    return answer


def health(base: str) -> dict:
    return http(base + "/health", None)[1]


def state(base: str) -> dict:
    return http(base + "/internal/state", None)[1]


def free_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1048576
    return float("nan")


# ── workloads: each returns a comparable result ──


def ocr_pages() -> list:
    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/models--datalab-to--chandra-ocr-2/snapshots/*/"
    )
    dirs = sorted(glob.glob(pattern))
    if not dirs:
        raise SystemExit("chandra-ocr-2 snapshot not found in the HF cache")
    pages = []
    # Pages with a short answer: a workload is run many times under load.
    for name in ("bench.png", "datalab-logo.png"):
        with open(os.path.join(dirs[-1], name), "rb") as f:
            pages.append(base64.b64encode(f.read()).decode())
    return pages


def run_ocr(base: str, model: str, ctx: dict) -> list:
    out = []
    for page in ctx["pages"]:
        # One greedy pass: the degeneration retries sample, and a sampled
        # page cannot be compared with another run of itself.
        status, body = post(
            base, "/v1/ocr", {"model": model, "image": page, "max_retries": 0}
        )
        if status != 200:
            raise RuntimeError(f"/v1/ocr {status}: {str(body)[:200]}")
        out.append(body["pages"][0]["markdown"])
    return out


def run_embed(base: str, model: str, ctx: dict) -> list:
    status, body = post(base, "/v1/embeddings", {"model": model, "input": PASSAGES})
    if status != 200:
        raise RuntimeError(f"/v1/embeddings {status}: {str(body)[:200]}")
    return [d["embedding"] for d in sorted(body["data"], key=lambda d: d["index"])]


def run_rerank(base: str, model: str, ctx: dict) -> list:
    status, body = post(
        base, "/v1/rerank", {"model": model, "query": QUERY, "documents": PASSAGES}
    )
    if status != 200:
        raise RuntimeError(f"/v1/rerank {status}: {str(body)[:200]}")
    return [r["relevance_score"] for r in sorted(body["results"], key=lambda r: r["index"])]


def run_transcribe(base: str, model: str, ctx: dict) -> str:
    boundary = "----atlas" + uuid.uuid4().hex[:12]
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode(),
        ctx["audio"],
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    status, body = http(
        base + "/v1/audio/transcriptions",
        b"".join(parts),
        f"multipart/form-data; boundary={boundary}",
    )
    if status != 200:
        raise RuntimeError(f"/v1/audio/transcriptions {status}: {str(body)[:200]}")
    return body["text"]


def cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def same_text(a, b) -> float:
    """Lowest similarity of two texts or two lists of texts."""
    if isinstance(a, str):
        a, b = [a], [b]
    return min(difflib.SequenceMatcher(None, x, y).ratio() for x, y in zip(a, b))


def same_vectors(a: list, b: list) -> float:
    return min(cosine(x, y) for x, y in zip(a, b))


def same_scores(a: list, b: list) -> float:
    """1 minus the largest difference of two score lists."""
    return 1.0 - max(abs(x - y) for x, y in zip(a, b))


# category -> (workload, comparison, limit a result must reach, what it measures)
KINDS = {
    "ocr": (run_ocr, same_text, 0.98, "text similarity"),
    # The stacked prefill of several inputs and the prefill of one input
    # differ by about 1e-3 in cosine (so does a prefix-cache hit of the main
    # model); which one an input takes depends on what arrives together.
    "embed": (run_embed, same_vectors, 0.995, "cosine"),
    "rerank": (run_rerank, same_scores, 0.99, "1 - score difference"),
    "transcribe": (run_transcribe, same_text, 1.0, "text similarity"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--main-model", required=True)
    ap.add_argument("--sidecars", required=True, help="comma-separated sidecar model ids")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--total", type=int, default=8, help="main-model answers under load")
    ap.add_argument("--save", help="write the measurements to this JSON file")
    args = ap.parse_args()
    base = args.url.rstrip("/")
    args.model, args.node = args.main_model, None  # what concurrent_repeat_check.call reads
    sidecars = args.sidecars.split(",")
    status, listing = http(base + "/v1/models", None)
    category = {m["id"]: (m.get("atlas") or {}).get("category") for m in listing["data"]}
    ctx = {"pages": ocr_pages()}
    with open(AUDIO, "rb") as f:
        ctx["audio"] = f.read()
    failures, report = [], {"sidecars": {}}

    def check(ok: bool, what: str) -> None:
        print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
        if not ok:
            failures.append(what)

    for model in sidecars:
        if category.get(model) not in KINDS:
            raise SystemExit(f"{model}: no workload for category {category.get(model)}")

    # 1. reference
    reference = {}
    if not args.no_reference:
        print("reference: every sidecar model as the only model", flush=True)
        for model in sidecars:
            workload = KINDS[category[model]][0]
            answer = switch(base, {"model": model, "role": "main"})
            t0 = time.monotonic()
            reference[model] = workload(base, model, ctx)
            print(f"  {model}: loaded in {answer.get('duration_ms')} ms, workload "
                  f"{time.monotonic() - t0:.1f} s", flush=True)
            report["sidecars"][model] = {"alone_secs": round(time.monotonic() - t0, 2)}

    # 2. mode
    print("mode: main model without and with sidecars", flush=True)
    switch(base, {"model": args.main_model})
    pool_alone = state(base)["kv_pool"]["reserved_bytes"]
    switch(base, {"model": args.main_model, "sidecars": True})
    pool_mode = state(base)["kv_pool"]["reserved_bytes"]
    h = health(base)
    check(h.get("sidecars_enabled") is True and h.get("sidecar") is None,
          "health reports the mode and no sidecar yet")
    check(pool_mode < pool_alone,
          f"KV pool with sidecars {pool_mode / 2**30:.1f} GiB < alone {pool_alone / 2**30:.1f} GiB")
    report["pool_alone_gib"] = round(pool_alone / 2**30, 2)
    report["pool_mode_gib"] = round(pool_mode / 2**30, 2)
    time.sleep(2)
    free_at_mode = free_gib()
    report["free_at_mode_gib"] = round(free_at_mode, 1)

    # 3. per sidecar
    for n, model in enumerate(sidecars):
        workload, compare, limit, measure = KINDS[category[model]]
        print(f"sidecar {model}", flush=True)
        answer = switch(base, {"model": model})
        entry = report["sidecars"].setdefault(model, {})
        entry["switch_in_ms"] = answer.get("duration_ms")
        entry["used_gib"] = round(free_at_mode - free_gib(), 1)
        h = health(base)
        check(h.get("sidecar") == model and h.get("model") == args.main_model,
              f"in next to the main model after {answer.get('duration_ms')} ms "
              f"({entry['used_gib']} GiB)")
        if "nodes" not in answer:  # a master's answer lists nodes, not what went out
            check(answer.get("replaced") == (sidecars[n - 1] if n else None),
                  f"replaced {answer.get('replaced')}")
        t0 = time.monotonic()
        alone = workload(base, model, ctx)
        entry["sidecar_secs"] = round(time.monotonic() - t0, 2)
        base_result = reference.get(model, alone)
        if model in reference:
            score = compare(reference[model], alone)
            entry["vs_reference"] = round(score, 6)
            check(score >= limit, f"as a sidecar it answers as alone ({measure} {score:.6f})")

        stop, scores, errors = threading.Event(), [], []

        def loop():
            while not stop.is_set():
                try:
                    scores.append(compare(base_result, workload(base, model, ctx)))
                except Exception as e:  # noqa: BLE001 - reported as a failure below
                    errors.append(str(e))
                    return

        worker = threading.Thread(target=loop)
        worker.start()
        try:
            seeds = [uuid.uuid4().int for _ in range(args.total)]
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
                answers = list(pool.map(lambda s: repeat.call(args, s), seeds))
            entry["main_under_load_secs"] = round(time.monotonic() - t0, 1)
        finally:
            stop.set()
            worker.join()
        intact = sum(a["intact"] for a in answers)
        check(intact == args.total, f"main model under load: {intact}/{args.total} answers intact")
        check(not errors, f"sidecar requests under load: {errors[:1] or 'no error'}")
        low = min(scores) if scores else float("nan")
        entry["under_load_calls"], entry["under_load_lowest"] = len(scores), round(low, 6)
        check(bool(scores) and low >= limit,
              f"sidecar under load: {len(scores)} workloads, lowest {measure} {low:.6f}")

        other = sidecars[(n + 1) % len(sidecars)]
        if other != model:
            body = {"model": other, "input": PASSAGES[:1]} if category[other] == "embed" else None
            if body:
                status, _ = post(base, "/v1/embeddings", body)
                check(status == 409, f"a request for {other} (not in) gets {status}")

    # 4. memory
    print("memory after the sidecars", flush=True)
    switch(base, {"model": sidecars[0]})  # make sure the last one is replaced once more
    answer = switch(base, {"model": args.main_model})
    h = health(base)
    check(h.get("sidecar") is None and h.get("sidecars_enabled") is False,
          "a main switch without sidecars takes the sidecar out and ends the mode")
    switch(base, {"model": args.main_model, "sidecars": True})
    time.sleep(2)
    free_again = free_gib()
    report["free_after_gib"] = round(free_again, 1)
    check(abs(free_again - free_at_mode) < 2.0,
          f"free memory in the mode before {free_at_mode:.1f} GiB, after all sidecars "
          f"{free_again:.1f} GiB")

    # 5. no mode
    print("without sidecars", flush=True)
    switch(base, {"model": args.main_model})
    embed = next((m for m in sidecars if category[m] == "embed"), None)
    if embed:
        status, _ = post(base, "/v1/embeddings", {"model": embed, "input": PASSAGES[:1]})
        check(status == 409, f"without the mode a request for {embed} gets {status}")

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        with open(args.save, "w") as f:
            json.dump(report, f, indent=1)
    print("all checks passed" if not failures else f"{len(failures)} check(s) FAILED", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
