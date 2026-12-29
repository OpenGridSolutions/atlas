#!/usr/bin/env python3
"""Find the concurrency at which one node's throughput stops growing.

For each model the script switches the cluster to it, then sends the same
kind of call to ONE node with 1, 2, 4, ... calls in flight and measures the
work finished per second. The saturation level is the smallest level that
reaches 90 % of the best throughput: more calls in flight than that only
wait. This is the value for `[serving] concurrency` in the model's
MODEL.toml; it holds for the measured build and workload and has to be
measured again when batch size or prefill change.

Workload per category (every call is new text, so the prefix cache is cold):
  generative  chat completion, 300 output tokens       -> tokens/s
  embed       /v1/embeddings with 8 passages           -> calls/s
  rerank      /v1/rerank, one query and 8 documents    -> calls/s
  translate   /v1/translate, one paragraph             -> calls/s
  ocr         /v1/ocr, one page of the Chandra samples -> pages/s
  transcribe  /v1/audio/transcriptions, 11 s of speech -> calls/s

Usage:
  python3 tests/saturation_bench.py --switch-url http://127.0.0.1:11434 \
      --url http://192.168.4.56:11434 \
      --models RadixArk/Qwen4-35B-A3B-NVFP4,Qwen/Qwen3-Embedding-8B \
      --save logs/saturation/run.json
"""

import argparse
import base64
import concurrent.futures
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "..", "test_data", "whisper_jfk.wav")
PARAGRAPH = (
    "Die Hafenbehörde führt ein Buch über jedes Schiff, das am Kai festmacht: "
    "Name, Flagge, Tonnage, Ladung und die Stunde der Ankunft. "
)


def request(url: str, data: bytes, content_type: str, timeout: int = 1800):
    req = urllib.request.Request(url, data, {"Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, {"raw": e.read().decode(errors="replace")[:300]}


def post_json(url: str, body: dict):
    return request(url, json.dumps(body).encode(), "application/json")


def nonce() -> str:
    return uuid.uuid4().hex[:12]


def chat(base: str, model: str, ctx: dict):
    text = (
        f"Vorgang {nonce()}. {PARAGRAPH * 6}Schreibe einen ausführlichen Bericht "
        "über den Arbeitstag der Hafenbehörde, mindestens 400 Wörter."
    )
    status, body = post_json(
        base + "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 300,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    return status, (body.get("usage") or {}).get("completion_tokens", 0)


def embed(base: str, model: str, ctx: dict):
    texts = [f"Eintrag {nonce()}-{i}. {PARAGRAPH * 3}" for i in range(8)]
    status, _ = post_json(base + "/v1/embeddings", {"model": model, "input": texts})
    return status, 1


def rerank(base: str, model: str, ctx: dict):
    docs = [f"Eintrag {nonce()}-{i}. {PARAGRAPH * 3}" for i in range(8)]
    status, _ = post_json(
        base + "/v1/rerank",
        {"model": model, "query": f"Welche Ladung hatte Schiff {nonce()}?", "documents": docs},
    )
    return status, 1


def translate(base: str, model: str, ctx: dict):
    status, _ = post_json(
        base + "/v1/translate",
        {
            "model": model,
            "source_lang_code": "de",
            "target_lang_code": "en",
            "text": f"Vorgang {nonce()}. {PARAGRAPH * 3}",
        },
    )
    return status, 1


def ocr(base: str, model: str, ctx: dict):
    status, _ = post_json(base + "/v1/ocr", {"model": model, "image": ctx["page"]})
    return status, 1


def transcribe(base: str, model: str, ctx: dict):
    boundary = "----atlas" + nonce()
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode(),
        ctx["audio"],
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    status, _ = request(
        base + "/v1/audio/transcriptions",
        b"".join(parts),
        f"multipart/form-data; boundary={boundary}",
    )
    return status, 1


WORK = {
    "generative": (chat, "tokens/s"),
    "embed": (embed, "calls/s"),
    "rerank": (rerank, "calls/s"),
    "translate": (translate, "calls/s"),
    "ocr": (ocr, "pages/s"),
    "transcribe": (transcribe, "calls/s"),
}


def saturation(levels: list) -> int:
    """Smallest level that reaches 90 % of the best throughput."""
    best = max(l["per_s"] for l in levels)
    return next(l["concurrency"] for l in levels if l["per_s"] >= 0.9 * best)


def measure(args, model: str, category: str, ctx: dict) -> dict:
    call, unit = WORK[category]
    call(args.url, model, ctx)  # warm-up, not counted
    levels = []
    for c in args.levels:
        n = max(c * args.rounds, args.min_calls)
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            results = list(pool.map(lambda _: call(args.url, model, ctx), range(n)))
        wall = time.monotonic() - t0
        failed = sum(1 for status, _ in results if status != 200)
        work = sum(units for status, units in results if status == 200)
        level = {
            "concurrency": c,
            "calls": n,
            "failed": failed,
            "wall_s": round(wall, 2),
            "per_s": round(work / wall, 3),
        }
        levels.append(level)
        print(f"  {model} c={c}: {level['per_s']} {unit} ({n} calls, {failed} failed)", flush=True)
    return {
        "model": model,
        "category": category,
        "unit": unit,
        "levels": levels,
        "saturation": saturation(levels),
    }


def context() -> dict:
    ctx = {}
    pages = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--datalab-to--chandra-ocr-2/snapshots/*/bench.png"
            )
        )
    )
    if pages:
        with open(pages[-1], "rb") as f:
            ctx["page"] = base64.b64encode(f.read()).decode()
    if os.path.exists(AUDIO):
        with open(AUDIO, "rb") as f:
            ctx["audio"] = f.read()
    return ctx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True, help="the node to measure")
    ap.add_argument("--switch-url", required=True, help="where to switch models (master)")
    ap.add_argument("--models", required=True, help="comma-separated model ids")
    ap.add_argument("--levels", default="1,2,4,8,16")
    ap.add_argument("--rounds", type=int, default=2, help="calls per level = level x rounds")
    ap.add_argument("--min-calls", type=int, default=8)
    ap.add_argument("--restore", help="model to switch back to at the end")
    ap.add_argument("--save")
    args = ap.parse_args()
    args.levels = [int(x) for x in args.levels.split(",")]
    args.url = args.url.rstrip("/")
    args.switch_url = args.switch_url.rstrip("/")

    status, listing = request(args.url + "/v1/models", None, "application/json")
    categories = {m["id"]: (m.get("atlas") or {}).get("category") for m in listing["data"]}
    ctx = context()
    report = []
    try:
        for model in args.models.split(","):
            category = categories.get(model)
            if category not in WORK:
                print(f"{model}: no workload for category {category}, skipped", flush=True)
                continue
            status, body = post_json(args.switch_url + "/admin/models/switch", {"model": model})
            if status != 200:
                print(f"{model}: switch failed ({status} {body}), skipped", flush=True)
                continue
            result = measure(args, model, category, ctx)
            report.append(result)
            print(f"{model}: saturation at {result['saturation']}", flush=True)
            if args.save:
                os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
                with open(args.save, "w") as f:
                    json.dump(report, f, indent=1)
    finally:
        if args.restore:
            status, body = post_json(
                args.switch_url + "/admin/models/switch", {"model": args.restore}
            )
            print(f"restored {args.restore}: {status}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
