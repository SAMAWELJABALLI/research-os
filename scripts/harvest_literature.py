"""Harvest bibliographic records from Crossref (reliable, keyless).

Saves research/lit_records.json. Run with `python3 -u` and poll the log.
"""
import json
import time
import urllib.parse
import urllib.request

QUERIES = [
    "calibration multilingual question answering large language models",
    "cross-lingual confidence estimation language model",
    "verbalized confidence large language models calibration",
    "selective prediction abstention question answering",
    "Belebele reading comprehension benchmark languages",
    "TyDi QA typologically diverse question answering",
    "multilingual calibration low-resource languages",
    "calibration of large language models Geng",
    "unanswerable questions evidence sufficiency LLM",
    "language model uncertainty cross-lingual transfer",
    "risk coverage selective classification abstention",
    "multilingual evaluation reliability consistency",
    "temperature scaling calibration neural networks",
    "semantic entropy uncertainty language models",
    "abstention selective question answering transformer",
    "cross-lingual consistency multilingual models",
]

UA = {"User-Agent": "LINGUAFIDE-research/1.0 (mailto:research@example.org)"}


def crossref(q, rows=10):
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode({
        "query.bibliographic": q, "rows": rows,
        "select": "title,DOI,container-title,issued,author,type,is-referenced-by-count"})
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25) as r:
                d = json.loads(r.read().decode("utf-8"))
            out = []
            for it in d["message"]["items"]:
                out.append({
                    "title": (it.get("title") or [""])[0],
                    "doi": it.get("DOI"),
                    "venue": (it.get("container-title") or [""])[0],
                    "year": (it.get("issued", {}).get("date-parts", [[None]])[0][0]),
                    "authors": [f"{a.get('given','')} {a.get('family','')}".strip()
                                for a in it.get("author", [])][:6],
                    "cites": it.get("is-referenced-by-count"),
                })
            return out
        except Exception as e:  # noqa: BLE001
            print("  retry", k, type(e).__name__, str(e)[:80], flush=True)
            time.sleep(2 + 2 * k)
    return []


def main():
    records = {}
    for q in QUERIES:
        print("Q:", q, flush=True)
        records[q] = crossref(q)
        print("   ->", len(records[q]), flush=True)
        time.sleep(1.0)
    with open("research/lit_records.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print("saved", sum(len(v) for v in records.values()), "records", flush=True)


if __name__ == "__main__":
    main()
