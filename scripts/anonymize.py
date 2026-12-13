"""Produce an anonymised copy of the submission material (ARR double-blind).

Copies the manuscript and the dataset documentation, removes every author
identifier, then re-reads the copy and fails if anything identifying remains.
The identity is read from CITATION.cff, which is the single place it is declared.

Usage:
    python3 scripts/anonymize.py [--out submission/anonymous] [--allow-surname]

Exit codes: 0 clean, 1 residual identifier found, 2 identity not filled in.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFF = os.path.join(ROOT, "CITATION.cff")

COPY = ["paper", "data/DATASET_CARD.md", "data/README.md"]
TEXT_EXT = {".tex", ".bib", ".md", ".txt", ".sty", ".bst", ".json", ".yaml", ".yml", ".cff"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
HOME = re.compile(r"/(?:Users|home)/[\w.-]+")
PLACEHOLDER = "NOM"


def load_identity() -> tuple[str, str, str]:
    text = open(CFF, encoding="utf-8").read()
    fam = re.search(r'family-names:\s*"([^"]*)"', text)
    giv = re.search(r'given-names:\s*"([^"]*)"', text)
    aff = re.search(r'affiliation:\s*"([^"]*)"', text)
    if not (fam and giv and aff):
        sys.exit("CITATION.cff : champs family-names / given-names / affiliation absents")
    return fam.group(1).strip(), giv.group(1).strip(), aff.group(1).strip()


def build_rules(family: str, given: str, affiliation: str) -> list[tuple[re.Pattern, str]]:
    variants = {
        f"{given} {family}", f"{family} {given}", f"{family}, {given}",
        f"{given} {family}".upper(), family.upper(),
    }
    rules = [(re.compile(re.escape(v)), "Anonymous") for v in sorted(variants, key=len, reverse=True)]
    rules += [
        (re.compile(re.escape(affiliation)), "Anonymous institution"),
        (re.compile(r"Université de Bordeaux|Universite de Bordeaux"), "Anonymous institution"),
        (re.compile(r"LaBRI[^.)\n]*"), "Anonymous institution"),
        (re.compile(r"CNRS UMR 5800"), "Anonymous institution"),
        (EMAIL, "anonymous@example.org"),
        (HOME, "/home/user"),
        (re.compile(r"⟨NOM PRÉNOM⟩"), "Anonymous"),
    ]
    return rules


def scrub(text: str, rules) -> str:
    for pattern, repl in rules:
        text = pattern.sub(repl, text)
    return text


def copy_tree(src: str, dst: str) -> None:
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", "submission", "archive_events", "prior_work"}]
        rel = os.path.relpath(dirpath, src)
        target = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(target, exist_ok=True)
        for name in filenames:
            s, d = os.path.join(dirpath, name), os.path.join(target, name)
            if os.path.splitext(name)[1].lower() in TEXT_EXT:
                with open(s, encoding="utf-8", errors="replace") as f:
                    body = f.read()
                with open(d, "w", encoding="utf-8") as f:
                    f.write(scrub(body, RULES))
            else:
                shutil.copy2(s, d)


def scan(out: str, family: str, given: str) -> list[str]:
    probes = [
        ("nom complet", re.compile(re.escape(f"{given} {family}"), re.I)),
        ("nom de famille seul", re.compile(rf"\b{re.escape(family)}\b")),
        ("affiliation", re.compile(r"Bordeaux|LaBRI|UMR\s*5800", re.I)),
        ("courriel", EMAIL),
        ("chemin personnel", HOME),
    ]
    hits: list[str] = []
    for dirpath, _, filenames in os.walk(out):
        for name in filenames:
            path = os.path.join(dirpath, name)
            if os.path.splitext(name)[1].lower() not in TEXT_EXT:
                continue
            for lineno, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
                for label, pattern in probes:
                    if pattern.search(line):
                        rel = os.path.relpath(path, out)
                        hits.append(f"{rel}:{lineno}: {label}: {line.strip()[:110]}")
    return hits


def check_sync(family: str, given: str) -> None:
    """Les fiches doivent porter le même nom que CITATION.cff, écrit en clair."""
    for rel in ("data/README.md", "data/DATASET_CARD.md"):
        text = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        if "⟨NOM PRÉNOM⟩" in text and f"{given} {family}" not in text:
            sys.exit(f"{rel} porte encore le placeholder ⟨NOM PRÉNOM⟩ : "
                     f"y écrire « {given} {family} » comme dans CITATION.cff")


def prune_bib(path: str, cited: set[str]) -> tuple[int, int]:
    """Ne garder que les entrées citées, pour que l'archive reste légère."""
    entries, current, key = [], [], None
    for line in open(path, encoding="utf-8"):
        if line.startswith("@"):
            if current and key in cited:
                entries.append("".join(current))
            current, key = [line], line[line.find("{") + 1:].split(",")[0].strip()
        elif current:
            current.append(line)
    if current and key in cited:
        entries.append("".join(current))
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(entries))
    return len(entries), len(cited)


def cited_keys(folder: str) -> set[str]:
    keys: set[str] = set()
    for dirpath, _, filenames in os.walk(folder):
        for name in filenames:
            if name.endswith(".tex"):
                text = open(os.path.join(dirpath, name), encoding="utf-8").read()
                for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", text):
                    keys.update(k.strip() for k in m.group(1).split(",") if k.strip())
    return keys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "submission", "anonymous"))
    ap.add_argument("--allow-surname", action="store_true",
                    help="ne pas échouer sur un nom de famille seul (références bibliographiques)")
    args = ap.parse_args()

    family, given, affiliation = load_identity()
    if family.strip() == PLACEHOLDER or given.strip() in {"PRÉNOM", "PRENOM", PLACEHOLDER}:
        sys.exit("identité non renseignée : compléter family-names / given-names dans CITATION.cff")

    check_sync(family, given)

    global RULES
    RULES = build_rules(family, given, affiliation)

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out, exist_ok=True)
    for rel in COPY:
        src = os.path.join(ROOT, rel)
        dst = os.path.join(args.out, rel)
        if os.path.isdir(src):
            copy_tree(src, dst)
        elif os.path.isfile(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            body = open(src, encoding="utf-8").read()
            open(dst, "w", encoding="utf-8").write(scrub(body, RULES))
        else:
            print(f"avertissement : {rel} absent", file=sys.stderr)

    bib = os.path.join(args.out, "paper", "_anthology_entries.bib")
    if os.path.exists(bib):
        kept, asked = prune_bib(bib, cited_keys(os.path.join(args.out, "paper")))
        if kept < asked:
            print(f"avertissement : {asked - kept} clé(s) citée(s) absente(s) du bib",
                  file=sys.stderr)
        print(f"bib réduit : {kept} entrées citées")

    hits = scan(args.out, family, given)
    hard = [h for h in hits if "nom de famille seul" not in h]
    soft = [h for h in hits if "nom de famille seul" in h]

    if hard or (soft and not args.allow_surname):
        print("IDENTIFIANTS RESTANTS :", file=sys.stderr)
        for h in (hard + soft)[:40]:
            print("  " + h, file=sys.stderr)
        sys.exit(1)

    print(f"archive anonymisée : {os.path.relpath(args.out, ROOT)}")
    print(f"fichiers : {sum(len(f) for _, _, f in os.walk(args.out))}")
    if soft:
        print(f"avertissement : {len(soft)} occurrence(s) du nom de famille seul, "
              "à relire (probablement des références)", file=sys.stderr)


RULES: list = []

if __name__ == "__main__":
    main()
