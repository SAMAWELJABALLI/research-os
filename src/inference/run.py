"""Checkpointed, batched inference runner for LINGUAFIDE.

Tasks
-----
main        4-option letter scoring on the parallel Belebele subset (E1-E3)
evidence    5-option letter scoring on LINGUAFIDE-QA conditions A and B (E4)
textscore   full-option sequence scoring on a subset (validity check)
verbalized  free-form answer + confidence on a subset (secondary confidence)

Every run appends JSONL to results/raw/<task>__<model_short>.jsonl and skips
(item_id, language, condition) tuples already present, so interrupted runs resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.inference.batch import make_batches, score_batch  # noqa: E402
from src.metrics.loader import selection_sets
from src.inference.prompts import (ABSTAIN_OPTION, build_prompt,  # noqa: E402
                                   build_verbalized_messages)
from src.inference.scoring import (extract_verbalized, score_option_texts,  # noqa: E402
                                   score_options)

LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]


def load_records(task: str, n_items: int, langs: list[str],
                 subset: str = "all") -> list[dict]:
    if task == "pilot":
        path = os.path.join(ROOT, "data", "pilot", "pilot.jsonl")
        recs = [json.loads(line) for line in open(path, encoding="utf-8")]
        return [r for r in recs if r["language"] in langs and r["condition"] == "A"]

    if task in ("main", "textscore"):
        path = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
        items = [json.loads(line) for line in open(path, encoding="utf-8")][:n_items]
        if subset != "all":
            keep = selection_sets()[subset]
            items = [it for it in items if it["item_id"] in keep]
        out = []
        for it in items:
            for lang in langs:
                L = it["langs"][lang]
                out.append({"item_id": it["item_id"], "language": lang, "condition": "A",
                            "passage": L["passage"], "question": L["question"],
                            "options": L["options"], "gold_index": it["gold_index"]})
        return out
    path = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    recs = [r for r in recs if r["language"] in langs and r["condition"] in ("A", "B")]
    keep = set(sorted({r["item_id"] for r in recs})[:n_items])
    return [r for r in recs if r["item_id"] in keep]


def prepare(task, records, tokenizer):
    for r in records:
        n_opts = 5 if task == "evidence" else 4
        options = list(r["options"]) + ([ABSTAIN_OPTION[r["language"]]] if n_opts == 5 else [])
        r["_options"] = options
        r["_n_opts"] = n_opts
        if task == "verbalized":
            msgs = build_verbalized_messages(r["passage"], r["question"], options)
            r["prompt"] = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
        else:
            r["prompt"] = build_prompt(tokenizer, r["passage"], r["question"], options)
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--model_short", required=True)
    ap.add_argument("--task", default="main",
                    choices=["main", "evidence", "textscore", "verbalized", "pilot"])
    ap.add_argument("--n_items", type=int, default=250)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--subset", default="all", choices=["all", "retained", "excluded"],
                    help="tâche main : tous les items, les 171 retenus ou les 229 écartés")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    langs = args.langs.split(",")
    out_path = os.path.join(ROOT, "results", "raw", f"{args.task}__{args.model_short}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    done = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            try:
                r = json.loads(line)
                done.add((r["item_id"], r["language"], r["condition"]))
            except json.JSONDecodeError:
                continue

    records = load_records(args.task, args.n_items, langs, args.subset)
    todo = [r for r in records if (r["item_id"], r["language"], r["condition"]) not in done]
    print(f"[{args.model_short}/{args.task}] total={len(records)} done={len(done)} "
          f"todo={len(todo)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True)
    model.eval()
    todo = prepare(args.task, todo, tokenizer)

    meta = {
        "model_id": args.model_id, "model_short": args.model_short, "task": args.task,
        "torch": torch.__version__, "python": platform.python_version(),
        "cpu_count": os.cpu_count(), "threads": args.threads, "dtype": "bfloat16",
        "batch_size": args.batch_size, "n_items_arg": args.n_items,
        "languages": langs, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "attn": "sdpa", "max_length": 2048,
    }
    with open(os.path.join(ROOT, "results", "logs",
                           f"meta__{args.task}__{args.model_short}.json"), "w") as f:
        json.dump(meta, f, indent=2)

    t_start = time.time()
    n_done = 0
    with open(out_path, "a", encoding="utf-8") as f:
        if args.task in ("main", "evidence", "pilot"):
            batches = make_batches(todo, tokenizer, args.batch_size)
            for bi, batch in enumerate(batches):
                prompts = [r["prompt"] for r in batch]
                scores = score_batch(model, tokenizer, prompts, batch[0]["_n_opts"])
                for r, sc in zip(batch, scores):
                    n_opts = r["_n_opts"]
                    row = {
                        "item_id": r["item_id"], "language": r["language"],
                        "condition": r["condition"], "model": args.model_short,
                        "n_options": n_opts, "gold_index": r["gold_index"],
                        "prompt_sha256": hashlib.sha256(r["prompt"].encode()).hexdigest()[:16],
                        **sc,
                    }
                    row["pred_index"] = int(max(range(n_opts), key=lambda i: sc["probs"][i]))
                    row["confidence"] = max(sc["probs"])
                    row["correct"] = int(row["pred_index"] == r["gold_index"])
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_done += 1
                f.flush()
                if (bi + 1) % 10 == 0:
                    el = time.time() - t_start
                    print(f"  batch {bi+1}/{len(batches)} rows={n_done} "
                          f"elapsed={el/60:.1f}m eta={el/max(1,n_done)*(len(todo)-n_done)/60:.1f}m",
                          flush=True)
        elif args.task == "verbalized":
            batches = make_batches(todo, tokenizer, args.batch_size)
            for batch in batches:
                enc = tokenizer([r["prompt"] for r in batch], return_tensors="pt",
                                padding=True, truncation=True, max_length=2048)
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
                for j, r in enumerate(batch):
                    resp = tokenizer.decode(gen[j, enc["input_ids"].shape[1]:],
                                            skip_special_tokens=True)
                    parsed = extract_verbalized(resp)
                    n_opts = r["_n_opts"]
                    letter = parsed["letter"]
                    pred = ("ABCDE".index(letter)
                            if letter and "ABCDE".index(letter) < n_opts else -1)
                    row = {
                        "item_id": r["item_id"], "language": r["language"],
                        "condition": r["condition"], "model": args.model_short,
                        "n_options": n_opts, "gold_index": r["gold_index"],
                        "response": resp, "pred_index": pred,
                        "confidence": (parsed["confidence_pct"] / 100.0
                                       if parsed["confidence_pct"] is not None else None),
                        "parse_ok": letter is not None and parsed["confidence_pct"] is not None,
                        "correct": int(pred == r["gold_index"]),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_done += 1
                f.flush()
                print(f"  rows={n_done}/{len(todo)}", flush=True)
        else:  # textscore
            for r in todo:
                sc = score_option_texts(model, tokenizer, r["prompt"], r["_options"])
                n_opts = r["_n_opts"]
                row = {
                    "item_id": r["item_id"], "language": r["language"],
                    "condition": r["condition"], "model": args.model_short,
                    "n_options": n_opts, "gold_index": r["gold_index"], **sc,
                    "pred_index": int(max(range(n_opts), key=lambda i: sc["text_probs"][i])),
                    "confidence": max(sc["text_probs"]),
                }
                row["correct"] = int(row["pred_index"] == r["gold_index"])
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                n_done += 1
    elapsed = time.time() - t_start
    # ru_maxrss est en octets sous macOS et en kilo-octets sous Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = rss / 1e9 if sys.platform == "darwin" else rss / 1e6
    timing = {"model_short": args.model_short, "task": args.task, "n_rows": n_done,
              "seconds": round(elapsed, 1),
              "seconds_per_item": round(elapsed / max(1, n_done), 3),
              "peak_memory_gb": round(peak_gb, 2), "batch_size": args.batch_size,
              "threads": args.threads}
    with open(os.path.join(ROOT, "results", "logs",
                           f"timing__{args.task}__{args.model_short}.json"), "w") as f:
        json.dump(timing, f, indent=2)
    print(f"[{args.model_short}/{args.task}] finished {n_done} rows in "
          f"{elapsed/60:.1f}m ({timing['seconds_per_item']}s/item, "
          f"{timing['peak_memory_gb']}GB peak) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
