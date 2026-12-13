"""Build paper/_anthology_entries.bib from the ACL Anthology master bibliography.

Every entry is copied verbatim from anthology.bib, so no reference is typed by hand
and every entry keeps its anthology URL. Keys that are not anthology keys (NeurIPS,
ICML, ICLR, journals) are reported as unresolved: they need a Crossref record or a
manual entry, checked against the publisher.

Usage:
    python3 scripts/build_bib.py --anthology /tmp/anthology.bib
    python3 scripts/build_bib.py --anthology /tmp/anthology.bib --download
"""
from __future__ import annotations

import argparse
import gzip
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
URL = "https://aclanthology.org/anthology.bib.gz"

# Cited key -> anthology key, where the manuscript uses a shorter key. The entry is
# copied under the cited key so the .tex files do not change.
ALIASES = {"clark2020tydi": "clark-etal-2020-tydi"}


def cited_keys() -> set[str]:
    keys: set[str] = set()
    for base in ("main.tex",):
        paths = [os.path.join(PAPER, base)]
        sec = os.path.join(PAPER, "sections")
        if os.path.isdir(sec):
            paths += [os.path.join(sec, f) for f in sorted(os.listdir(sec)) if f.endswith(".tex")]
        for p in paths:
            with open(p, encoding="utf-8") as f:
                s = f.read()
            for group in re.findall(r"\\cite[a-z]*\{([^}]+)\}", s):
                keys |= {c.strip() for c in group.split(",") if c.strip()}
    return keys


def load_anthology(path: str) -> dict[str, str]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    entries: dict[str, str] = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}\n", text, re.S):
        entries[m.group(2).strip()] = "@%s{%s,%s\n}\n" % (m.group(1), m.group(2).strip(), m.group(3))
    return entries


def download(dest: str) -> str:
    req = urllib.request.Request(URL, headers={"User-Agent": "build-bib/1.0"})
    data = urllib.request.urlopen(req, timeout=180).read()
    with open(dest, "wb") as f:
        f.write(data)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anthology", default="/tmp/anthology.bib")
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    src = args.anthology
    if args.download and not os.path.exists(src):
        src = download(src)
    if not os.path.exists(src):
        print(f"anthology introuvable : {src} (utiliser --download)", file=sys.stderr)
        return 1

    entries = load_anthology(src)
    keys = cited_keys()
    found = {}
    for k in sorted(keys):
        src_key = ALIASES.get(k, k)
        if src_key in entries:
            found[k] = entries[src_key].replace("{%s," % src_key, "{%s," % k, 1)
    missing = sorted(keys - set(found))

    out = os.path.join(PAPER, "_anthology_entries.bib")
    header = (
        "% Généré par scripts/build_bib.py — ne pas éditer à la main.\n"
        f"% Source : {URL}\n"
        f"% {len(found)} entrées copiées telles quelles depuis l'anthologie ACL.\n\n"
    )
    with open(out, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(found.values()))

    print(f"{len(found)} entrées écrites dans {os.path.relpath(out, ROOT)}")
    if missing:
        print(f"{len(missing)} clés hors anthologie, à traiter séparément :")
        for k in missing:
            print("  -", k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
