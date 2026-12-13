"""Structural checks on the manuscript, without a LaTeX installation.

Catches the failures that a missing compile would otherwise hide: a section that is
not included, a reference to a label that does not exist, a citation with no bib
entry, a leftover placeholder.

Usage:
    python3 scripts/check_manuscript.py
Exit code 1 if anything fails.
"""
from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")


def read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def tex_files() -> list[str]:
    out = [os.path.join(PAPER, "main.tex")]
    sec = os.path.join(PAPER, "sections")
    if os.path.isdir(sec):
        out += [os.path.join(sec, f) for f in sorted(os.listdir(sec)) if f.endswith(".tex")]
    return out


def main() -> int:
    problems: list[str] = []
    main_tex = read(os.path.join(PAPER, "main.tex"))

    # 1. Every section file is either included or deliberately listed as unused.
    included = set(re.findall(r"\\input\{([^}]+)\}", main_tex))
    for path in tex_files():
        if path.endswith("main.tex"):
            continue
        rel = os.path.relpath(path, PAPER).replace(os.sep, "/")
        rel = re.sub(r"\.tex$", "", rel)
        if rel not in included:
            problems.append(f"section non incluse : {rel}")

    # 2. Every \input target exists.
    for target in included:
        if not os.path.exists(os.path.join(PAPER, target + ".tex")):
            problems.append(f"\\input vers un fichier absent : {target}")

    # 3. Labels and references.
    labels, refs = set(), set()
    for path in tex_files():
        s = read(path)
        labels |= set(re.findall(r"\\label\{([^}]+)\}", s))
        refs |= set(re.findall(r"\\(?:ref|autoref|cref|Cref)\{([^}]+)\}", s))
    for r in sorted(refs - labels):
        problems.append(f"référence sans label : {r}")

    # 4. Citations against the bib files.
    keys = set()
    for name in os.listdir(PAPER):
        if name.endswith(".bib"):
            keys |= set(re.findall(r"@\w+\{([^,]+),", read(os.path.join(PAPER, name))))
    cites = set()
    for path in tex_files():
        for group in re.findall(r"\\cite[a-z]*\{([^}]+)\}", read(path)):
            cites |= {c.strip() for c in group.split(",")}
    for c in sorted(cites - keys):
        problems.append(f"citation sans entrée bib : {c}")

    # 5. Placeholders that must not survive to a submission.
    for path in tex_files():
        if path.endswith("main.tex"):
            continue  # the \TODO macro is defined there
        s = read(path)
        for m in re.finditer(r"\[TODO:[^\]]{0,60}", s):
            problems.append(f"TODO dans {os.path.relpath(path, ROOT)} : {m.group(0)}")
        if "TBD" in s and not path.endswith("main.tex"):
            problems.append(f"nom TBD dans {os.path.relpath(path, ROOT)}")

    if problems:
        print(f"{len(problems)} problème(s) :")
        for p in problems:
            print("  -", p)
        return 1
    print("manuscrit : aucune incohérence structurelle détectée")
    return 0


if __name__ == "__main__":
    sys.exit(main())
