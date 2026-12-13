"""Download public datasets used by LINGUAFIDE.

Only public, permissively licensed resources are fetched. No credentials needed.

Usage:
    python data/download.py --dataset belebele
    python data/download.py --dataset tydiqa
    python data/download.py --dataset all
"""
from __future__ import annotations

import argparse
import json
import os
import sys

LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]

# Revision épinglée : les fichiers commités dans data/raw/belebele/ ont été vérifiés
# octet pour octet contre ce commit (2026-12-13). Ne pas la changer sans revérifier
# les empreintes de data/metadata/checksums.sha256.
BELEBELE_REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
BELEBELE_LICENSE = "CC BY-SA 4.0"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def download_belebele() -> None:
    from huggingface_hub import hf_hub_download

    out = os.path.join(ROOT, "data", "raw", "belebele")
    os.makedirs(out, exist_ok=True)
    manifest = {"dataset": "facebook/belebele", "revision": BELEBELE_REVISION,
                "license": BELEBELE_LICENSE, "files": {}}
    for lang in LANGS:
        path = hf_hub_download(
            "facebook/belebele", f"data/{lang}.jsonl", repo_type="dataset",
            revision=BELEBELE_REVISION,
            local_dir=os.path.join(ROOT, "data", "raw", "_belebele_tmp"),
        )
        dst = os.path.join(out, f"{lang}.jsonl")
        os.replace(path, dst)
        manifest["files"][lang] = dst
        print(f"belebele {lang}: {sum(1 for _ in open(dst, encoding='utf-8'))} rows")
    with open(os.path.join(out, "download_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def download_tydiqa() -> None:
    from datasets import load_dataset

    out = os.path.join(ROOT, "data", "raw", "tydiqa")
    os.makedirs(out, exist_ok=True)
    ds = load_dataset("google-research-datasets/tydiqa", "secondary_task")
    ds.save_to_disk(out)
    print("tydiqa secondary_task:", {k: len(v) for k, v in ds.items()})
    print("columns:", ds["validation"].column_names)
    print("example:", json.dumps(ds["validation"][0], ensure_ascii=False)[:600])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all", choices=["belebele", "tydiqa", "all"])
    args = ap.parse_args()
    if args.dataset in ("belebele", "all"):
        download_belebele()
    if args.dataset in ("tydiqa", "all"):
        download_tydiqa()


if __name__ == "__main__":
    sys.exit(main())
