"""Append one entry per run to LEDGER.jsonl.

Written even when the run fails: an absent entry cannot be told apart from a run
that was never attempted, and the whole point of the ledger is to know what was
executed, on what machine, in what precision.

    python scripts/ledger.py --model_id Qwen/Qwen2.5-0.5B-Instruct \
        --model_short qwen25-0.5b --status ok --exit_code 0 --duration_s 330
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(ROOT, "LEDGER.jsonl")


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "machine": platform.machine(), "processor": platform.processor(),
           "cpu_count": os.cpu_count()}
    try:
        import torch
        out["torch"] = torch.__version__
        out["torch_threads"] = torch.get_num_threads()
    except Exception:
        out["torch"] = None
    for mod in ("transformers", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    try:
        import mlx.core as mx
        out["mlx"] = getattr(mx, "__version__", "installed")
    except Exception:
        out["mlx"] = None
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        out["ram_gb"] = round(total, 1)
    except Exception:
        out["ram_gb"] = None
    try:
        out["git_commit"] = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
        out["git_branch"] = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        out["git_commit"] = out["git_branch"] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--model_short", required=True)
    ap.add_argument("--task", default="main")
    ap.add_argument("--backend", default="transformers")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--subset", default="retained")
    ap.add_argument("--langs", default="")
    ap.add_argument("--status", required=True, choices=["ok", "failed", "partial"])
    ap.add_argument("--exit_code", type=int, default=0)
    ap.add_argument("--duration_s", type=float, default=None)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    raw = os.path.join(ROOT, "results", "raw", f"{args.task}__{args.model_short}.jsonl")
    rows, per_lang = 0, {}
    if os.path.exists(raw):
        for line in open(raw, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows += 1
                per_lang[r["language"]] = per_lang.get(r["language"], 0) + 1

    timing = os.path.join(ROOT, "results", "logs", f"timing__{args.task}__{args.model_short}.json")
    peak = None
    if os.path.exists(timing):
        try:
            peak = json.load(open(timing, encoding="utf-8")).get("peak_memory_gb")
        except Exception:
            peak = None

    entry = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model_id": args.model_id, "model_short": args.model_short,
        "task": args.task, "backend": args.backend, "device": args.device,
        "dtype": args.dtype, "subset": args.subset,
        "langs": [x for x in args.langs.split(",") if x],
        "status": args.status, "exit_code": args.exit_code,
        "duration_s": args.duration_s, "rows_total": rows, "rows_per_lang": per_lang,
        "peak_memory_gb": peak, "raw_file": os.path.relpath(raw, ROOT),
        "note": args.note,
        **versions(),
    }
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"ledger: {args.status} {args.model_short} {args.langs} rows={rows}")


if __name__ == "__main__":
    main()
