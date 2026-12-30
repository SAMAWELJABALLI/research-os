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
import math
import os
import platform
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.inference.batching import make_batches  # noqa: E402
from src.inference.letters import letter_token_ids  # noqa: E402
from src.metrics.loader import secondary_subset, selection_sets  # noqa: E402
from src.inference.prompts import (ABSTAIN_OPTION, build_prompt,  # noqa: E402
                                   build_verbalized_messages)

LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]

# Conditions lues par défaut. La tâche verbalisée ne mesure que A : la comparaison
# lettres vs verbalisée se fait sur les mêmes items et la même condition que E4-A.
DEFAULT_CONDITIONS = {"main": ("A",), "pilot": ("A",), "evidence": ("A", "B"),
                      "verbalized": ("A",), "textscore": ("A",)}

# Le pré-enregistrement impose des modèles non quantifiés : la quantification
# déplace les probabilités qu'on mesure. Une étude de sensibilité 4 bits est
# autorisée, mais elle porte son propre drapeau et son propre chemin de sortie.
ALLOWED_DTYPES = ("float32", "bfloat16")

# Un run s'arrête si le modèle ne répond plus avec des lettres : probabilités non
# finies, hors [0,1], ou masse des options effondrée. C'est le garde-fou fp16
# (docs/06_critere_precision.md) : certaines familles débordent, et un débordement
# silencieux produirait des chiffres plausibles et faux.
MASS_ABORT = 0.5
MASS_WARN = 0.9
MAX_TOKENS = 2048


def check_scores(scores: list[dict]) -> list[dict]:
    problems = []
    for sc in scores:
        probs = sc["probs"]
        if any((not math.isfinite(p)) or p < 0.0 or p > 1.0 for p in probs):
            problems.append({"why": "probabilité non finie ou hors [0,1]", "probs": probs})
        elif abs(sum(probs) - 1.0) > 1e-4:
            problems.append({"why": "les probabilités ne somment pas à 1", "probs": probs})
        m = sc.get("letter_mass")
        if m is None or not math.isfinite(m) or m < MASS_ABORT:
            problems.append({"why": "masse des options effondrée", "letter_mass": m})
    return problems


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_transformers(model_id: str, threads: int, head_fp32: bool = False,
                      dtype: str = "bfloat16", device: str = "cpu",
                      revision: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.inference.batch import score_batch
    from src.inference.scoring import head_fp32_weight

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch_dtype, attn_implementation="sdpa", low_cpu_mem_usage=True)
    if device == "cuda" and dtype == "float32":
        # TF32 est le piège du GPU : mêmes tenseurs, 10 bits de mantisse, et rien
        # ne le signale. Ce serait réintroduire la perte de précision que §6.5 exclut.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        if torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("précision matmul fp32 non garantie (TF32 actif)")
    if device != "cpu":
        model = model.to(device)
    model.eval()
    head = head_fp32_weight(model) if head_fp32 else None
    scorer = lambda prompts, n_opts: score_batch(  # noqa: E731
        model, tokenizer, prompts, n_opts, head=head)
    return model, tokenizer, scorer, {"torch": torch.__version__, "attn": "sdpa",
                                      "param_dtype": str(next(model.parameters()).dtype),
                                      "device": device,
                                      "revision": getattr(model.config, "_commit_hash", None)}


def load_mlx(model_id: str, head_fp32: bool = False, dtype: str = "bfloat16",
             revision: str | None = None):
    import mlx.core as mx

    from src.inference import mlx_backend

    commit = mlx_backend.snapshot(model_id, revision)[1]
    model, tokenizer = mlx_backend.load(model_id, commit)
    mlx_backend.to_dtype(model, {"float32": mx.float32, "bfloat16": mx.bfloat16}[dtype])
    head = mlx_backend.head_fp32_weight(model) if head_fp32 else None
    mlx_backend.reset_peak()
    scorer = lambda prompts, n_opts: mlx_backend.score_batch(  # noqa: E731
        model, tokenizer, prompts, n_opts, head=head)
    import importlib.metadata as md

    try:
        mlx_version = md.version("mlx")
    except md.PackageNotFoundError:
        mlx_version = "unknown"
    return model, tokenizer, scorer, {"mlx": mlx_version, "quantized": False,
                                      "revision": commit}


def subset_ids(name: str) -> set[str]:
    if name == "secondary":
        return secondary_subset()
    return selection_sets()[name]


def load_records(task: str, n_items: int, langs: list[str],
                 subset: str = "all", conditions: tuple[str, ...] | None = None,
                 source: str = "bench") -> list[dict]:
    if task == "pilot" or source == "pilot":
        path = os.path.join(ROOT, "data", "pilot", "pilot.jsonl")
        recs = [json.loads(line) for line in open(path, encoding="utf-8")]
        return [r for r in recs if r["language"] in langs and r["condition"] == "A"]

    if task in ("main", "textscore"):
        path = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
        items = [json.loads(line) for line in open(path, encoding="utf-8")][:n_items]
        if subset != "all":
            keep = subset_ids(subset)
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
    conds = conditions or DEFAULT_CONDITIONS[task]
    recs = [r for r in recs if r["language"] in langs and r["condition"] in conds]
    keep = set(sorted({r["item_id"] for r in recs})[:n_items])
    if subset != "all":
        keep &= subset_ids(subset)
    return [r for r in recs if r["item_id"] in keep]


def prepare(task, records, tokenizer):
    for r in records:
        # verbalized : mêmes cinq options que E4-A, sinon la comparaison
        # lettres vs verbalisée porterait sur deux tâches différentes
        n_opts = 5 if task in ("evidence", "verbalized") else 4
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
    ap.add_argument("--revision", default=None,
                    help="commit Hugging Face ; le commit chargé est écrit dans chaque ligne")
    ap.add_argument("--task", default="main",
                    choices=["main", "evidence", "textscore", "verbalized", "pilot"])
    ap.add_argument("--n_items", type=int, default=250)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--subset", default="all",
                    choices=["all", "retained", "excluded", "secondary"],
                    help="tous les items, les retenus, les écartés (E7), ou le "
                         "sous-ensemble secondaire de 50 items (data/metadata/secondary_subset.json)")
    ap.add_argument("--conditions", default=None,
                    help="conditions à lire, ex. A,B,C. Défaut par tâche : evidence A,B ; "
                         "verbalized, textscore et main A")
    ap.add_argument("--source", default="bench", choices=["bench", "pilot"],
                    help="pilot : items hors benchmark (data/pilot), pour tester un format")
    ap.add_argument("--exclude", default="",
                    help="item_id à écarter, séparés par des virgules (ex. l'exemple few-shot)")
    ap.add_argument("--backend", default="transformers", choices=["transformers", "mlx"],
                    help="mlx : Apple Silicon, un prompt à la fois, sans quantification")
    ap.add_argument("--dtype", default="float32", choices=ALLOWED_DTYPES,
                    help="float32 par défaut (§6.5) : bf16 déplace 12 à 14 %% des réponses "
                         "et n'est admis que pour la mesure descriptive")
    ap.add_argument("--head", default="model", choices=["model", "float32"],
                    help="float32 : calcule les logits de la dernière position en fp32, "
                         "les poids du modèle restent dans la précision demandée")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                    help="auto : cuda, puis mps, puis cpu. En fp32 sur cuda, TF32 est "
                         "désactivé et vérifié")
    ap.add_argument("--max_seconds", type=float, default=None,
                    help="arrêt propre au-delà (§9 : le double de l'estimation du pilote)")
    args = ap.parse_args()
    # Le run des écartés (E7) complète main__<modèle>.jsonl : il garde ses propres
    # journaux pour ne pas effacer ceux du run principal.
    log_name = f"{args.task}__{args.model_short}" + ("__excluded" if args.subset == "excluded" else "")

    if args.backend == "mlx" and args.task in ("verbalized", "textscore"):
        ap.error("les tâches verbalized et textscore ne sont implémentées que pour transformers")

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

    conditions = tuple(args.conditions.split(",")) if args.conditions else None
    records = load_records(args.task, args.n_items, langs, args.subset,
                           conditions, args.source)
    excluded = {x for x in args.exclude.split(",") if x}
    if excluded:
        records = [r for r in records if r["item_id"] not in excluded]
    todo = [r for r in records if (r["item_id"], r["language"], r["condition"]) not in done]
    print(f"[{args.model_short}/{args.task}] total={len(records)} done={len(done)} "
          f"todo={len(todo)}", flush=True)

    if not todo:
        # Ne pas écraser meta__ et timing__ : ils décrivent le run qui a produit les lignes.
        print("rien à faire : toutes les lignes sont déjà écrites", flush=True)
        return

    head_fp32 = args.head == "float32"
    loader = load_mlx if args.backend == "mlx" else load_transformers
    model, tokenizer, scorer, backend_meta = (
        loader(args.model_id, head_fp32, args.dtype, args.revision) if args.backend == "mlx"
        else loader(args.model_id, args.threads, head_fp32, args.dtype,
                    resolve_device(args.device), args.revision))
    todo = prepare(args.task, todo, tokenizer)
    # Au-delà de MAX_TOKENS, un moteur couperait le début du prompt et l'autre la fin.
    longest = max(len(tokenizer.encode(r["prompt"])) for r in todo)
    print(f"  prompt le plus long : {longest} jetons (limite {MAX_TOKENS})", flush=True)
    if longest > MAX_TOKENS:
        sys.exit("[ARRÊT] un prompt serait tronqué : aucune ligne écrite")

    meta = {
        "model_id": args.model_id, "model_short": args.model_short, "task": args.task,
        "backend": args.backend, "dtype": args.dtype, "head": args.head,
        **backend_meta,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(), "threads": args.threads,
        "batch_size": args.batch_size, "n_items_arg": args.n_items,
        "languages": langs, "conditions": list(conditions or DEFAULT_CONDITIONS[args.task]),
        "subset": args.subset, "source": args.source,
        "excluded": sorted(excluded),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "max_length": 2048,
    }
    if args.task in ("main", "evidence", "pilot"):
        meta["letter_token_ids"] = letter_token_ids(
            tokenizer, max(r["_n_opts"] for r in todo), [todo[0]["prompt"]])
    with open(os.path.join(ROOT, "results", "logs",
                           f"meta__{log_name}.json"), "w") as f:
        json.dump(meta, f, indent=2)

    t_start = time.time()
    n_done = 0
    with open(out_path, "a", encoding="utf-8") as f:
        if args.task in ("main", "evidence", "pilot"):
            batches = make_batches(todo, tokenizer, args.batch_size)
            for bi, batch in enumerate(batches):
                if args.max_seconds and time.time() - t_start > args.max_seconds:
                    f.flush()
                    print(f"[ARRÊT] plus de {args.max_seconds:.0f} s : {n_done} lignes écrites "
                          f"et conservées (§9)", flush=True)
                    sys.exit(3)
                prompts = [r["prompt"] for r in batch]
                scores = scorer(prompts, batch[0]["_n_opts"])
                problems = check_scores(scores)
                if problems:
                    guard_path = os.path.join(
                        ROOT, "results", "logs", f"guard__{args.task}__{args.model_short}.json")
                    os.makedirs(os.path.dirname(guard_path), exist_ok=True)
                    with open(guard_path, "w") as g:
                        json.dump({"backend": args.backend, "dtype": args.dtype,
                                   "head": args.head, "task": args.task,
                                   "rows_written": n_done, "problems": problems[:20]}, g,
                                  indent=2)
                    print(f"[ARRÊT] {len(problems)} valeur(s) anormale(s) : "
                          f"{problems[0]['why']}. Journal : {guard_path}. "
                          f"Une famille qui déborde en {args.dtype} doit passer en fp32 "
                          f"ou être écartée (docs/06_critere_precision.md).", flush=True)
                    sys.exit(2)
                low = [sc["letter_mass"] for sc in scores if sc["letter_mass"] < MASS_WARN]
                if low and n_done == 0:
                    print(f"  [avertissement] masse des options basse : {min(low):.3f}",
                          flush=True)
                for r, sc in zip(batch, scores):
                    n_opts = r["_n_opts"]
                    row = {
                        "item_id": r["item_id"], "language": r["language"],
                        "condition": r["condition"], "model": args.model_short,
                        "n_options": n_opts, "gold_index": r["gold_index"],
                        "revision": backend_meta.get("revision"),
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
            from src.inference.scoring import _on_device, extract_verbalized
            # Génération : padding à gauche obligatoire. Avec le padding à droite,
            # le modèle continue la séquence après les jetons de remplissage et la
            # réponse générée ne dépend plus de la question.
            tokenizer.padding_side = "left"
            batches = make_batches(todo, tokenizer, args.batch_size)
            for batch in batches:
                enc = tokenizer([r["prompt"] for r in batch], return_tensors="pt",
                                padding=True, truncation=True, max_length=2048)
                enc = _on_device(enc, model)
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
                        "pattern": parsed["pattern"], "ambiguous": parsed["ambiguous"],
                        "letters_seen": parsed["letters_seen"],
                        "correct": int(pred == r["gold_index"]),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_done += 1
                f.flush()
                print(f"  rows={n_done}/{len(todo)}", flush=True)
        else:  # textscore
            from src.inference.scoring import score_option_texts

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
    if args.backend == "mlx":
        from src.inference import mlx_backend
        peak_gb, peak_src = mlx_backend.peak_gb(), "mlx.get_peak_memory"
    else:
        # ru_maxrss est en octets sous macOS et en kilo-octets sous Linux.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_gb, peak_src = round(rss / 1e9 if sys.platform == "darwin" else rss / 1e6, 2), "ru_maxrss"
    timing = {"model_short": args.model_short, "task": args.task, "n_rows": n_done,
              "backend": args.backend, "dtype": args.dtype,
              "seconds": round(elapsed, 1),
              "seconds_per_item": round(elapsed / max(1, n_done), 3),
              "peak_memory_gb": peak_gb, "peak_memory_source": peak_src,
              "memory_budget_gb": 12.0,
              "memory_margin_gb": (round(12.0 - peak_gb, 2)
                                   if peak_gb is not None else None),
              "batch_size": args.batch_size, "threads": args.threads}
    with open(os.path.join(ROOT, "results", "logs",
                           f"timing__{log_name}.json"), "w") as f:
        json.dump(timing, f, indent=2)
    print(f"[{args.model_short}/{args.task}] finished {n_done} rows in "
          f"{elapsed/60:.1f}m ({timing['seconds_per_item']}s/item, "
          f"{timing['peak_memory_gb']}GB peak) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
