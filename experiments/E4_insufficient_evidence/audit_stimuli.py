"""Audit des stimuli : les conditions B et C privent-elles vraiment le passage ?

Écrit `results/tables/stimuli_audit.csv`, une ligne par (item, langue), et résume les
cellules où la transformation est sans effet (§12.4).

    python3 experiments/E4_insufficient_evidence/audit_stimuli.py
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.loader import LANG_NAME  # noqa: E402
from src.metrics.stimuli import audit_cells, ineffective_cells, load_records  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables",
                                                  "stimuli_audit.csv"))
    args = ap.parse_args()

    recs = load_records()
    rows = audit_cells(recs)
    cols = list(rows[0])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

    bad = ineffective_cells(recs)
    print(f"{len(rows)} cellules (item, langue)")
    for c in ("B", "C"):
        same = [r for r in rows if r.get(f"{c}_same_as_A") == 1]
        leaks = [r[f"{c}_leak"] for r in rows if r.get(f"{c}_leak") is not None]
        fracs = [r[f"{c}_len_frac"] for r in rows if r.get(f"{c}_len_frac") is not None]
        print(f"\ncondition {c} : sans effet {len(same)}/{len(rows)}, "
              f"inutilisable {len(bad[c])} ; fuite moyenne {sum(leaks)/len(leaks):.3f}, "
              f"max {max(leaks):.3f} ; longueur restante moyenne "
              f"{sum(fracs)/len(fracs):.2f}, min {min(fracs):.2f}")
        per_lang = {}
        for _, lang in bad[c]:
            per_lang[lang] = per_lang.get(lang, 0) + 1
        print("   par langue : " + ", ".join(f"{LANG_NAME[k]} {v}" for k, v in
                                             sorted(per_lang.items())))
    print(f"\nunion B et C : {len(bad['B'] | bad['C'])} cellules ; "
          f"B seul {len(bad['B'] - bad['C'])}, C seul {len(bad['C'] - bad['B'])}")


if __name__ == "__main__":
    main()
