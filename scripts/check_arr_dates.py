"""Print the official ARR cycle dates and flag anything newer than a given cycle.

ARR publishes cycles one or two at a time. Run this periodically; when a cycle
after the one you target appears, the table is printed and the exit code is 2.

Usage:
    python3 scripts/check_arr_dates.py                 # latest published cycle
    python3 scripts/check_arr_dates.py --after "January 2027"
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import urllib.request

URL = "https://aclrollingreview.org/dates"
UA = "Mozilla/5.0 (compatible; arr-dates-check/1.0)"


def fetch() -> str:
    req = urllib.request.Request(URL, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")


def rows(page: str) -> list[list[str]]:
    page = re.sub(r"<script.*?</script>", "", page, flags=re.S)
    page = re.sub(r"<style.*?</style>", "", page, flags=re.S)
    out = []
    for r in re.findall(r"<tr>(.*?)</tr>", page, re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                 for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
        if cells:
            out.append(cells)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", default=None,
                    help='cycle name, e.g. "January 2027"; exit 2 if a later cycle exists')
    args = ap.parse_args()

    table = rows(fetch())
    cycles = [r for r in table if re.match(r"^[A-Z][a-z]+ \d{4}$", r[0])]
    venues = [r for r in table
              if r[0].split() and r[0].split()[0] in {"EMNLP", "AACL", "EACL",
                                                      "NAACL", "COLING", "ACL"}]

    print("Cycles ARR publiés")
    for r in cycles:
        print("  " + " | ".join(r))

    if venues:
        print("\nDates limites par conférence")
        for r in venues:
            print("  " + " | ".join(r))

    if not args.after:
        return 0
    later = [r[0] for r in cycles if r[0] != args.after and _is_after(r[0], args.after)]
    if later:
        print(f"\nNOUVEAU : cycle(s) postérieur(s) à {args.after} publié(s) : {', '.join(later)}")
        return 2
    print(f"\nAucun cycle postérieur à {args.after} n'est encore publié.")
    return 0


def _is_after(a: str, b: str) -> bool:
    months = ["January", "February", "March", "April", "May", "June", "July",
              "August", "September", "October", "November", "December"]
    try:
        ma, ya = a.split()
        mb, yb = b.split()
        return (int(ya), months.index(ma)) > (int(yb), months.index(mb))
    except ValueError:
        return False


if __name__ == "__main__":
    sys.exit(main())
