"""The appendix must be generated from the report, not retyped.

A table typed by hand drifts from the numbers it claims to report. These tests
check that the generator reads the verdicts and the quantities from the JSON.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.E9_parity.appendix import cell_rows, worst  # noqa: E402

LANGS = ["eng_Latn", "fra_Latn"]


def _ci(lo, hi):
    return {"estimate": (lo + hi) / 2, "ci_low": lo, "ci_high": hi}


def _report():
    def cell(prec, ece, verdict=None, decides=False):
        return {"info": {"precision": prec},
                "metrics": {"ece": dict(zip(LANGS, ece)), "pred": {}},
                "health": {},
                "items": {}}

    def rep(conf, bias, brier, flips):
        return {"conf": {"eng_Latn": _ci(-conf, conf)},
                "bias_pair": {"eng_Latn|fra_Latn": _ci(-bias, bias)},
                "brier": {"eng_Latn": _ci(-brier, brier)},
                "brier_pair": {"eng_Latn|fra_Latn": _ci(-brier, brier)},
                "flips": {"eng_Latn": _ci(0, flips)},
                "flips_total": flips, "failures": []}

    return {"langs": LANGS, "models": {"org/model-x": {
        "runs": {"hf/fp32": cell("fp32", [0.20, 0.30]),
                 "hf/fp16": cell("fp16", [0.21, 0.30]),
                 "hf/bf16": cell("bf16", [0.22, 0.31])},
        "precision": {"hf/fp16": rep(0.0018, 0.0028, 0.0153, 0.01),
                      "hf/bf16": rep(0.0088, 0.0135, 0.0253, 0.048)},
        "verdicts": {"hf/fp16": {"decides": True, "adopted": False},
                     "hf/bf16": {"decides": False, "adopted": None}}}}}


def test_worst_takes_the_upper_bound_in_absolute_value():
    d = {"a": _ci(-0.001, 0.001), "b": _ci(-0.02, 0.004)}
    assert worst(d) == 0.02


def test_rows_carry_the_verdict_from_the_report():
    rows = cell_rows(_report()["models"]["org/model-x"], "model-x", LANGS)
    by_prec = {r["prec"]: r for r in rows}
    assert by_prec["fp32"]["verdict"] == "---"
    assert by_prec["fp16"]["verdict"].startswith("refus")
    assert by_prec["bf16"]["verdict"] == "descriptif"
    assert by_prec["fp16"]["brier"] == 0.0153
    assert by_prec["fp32"]["conf"] is None
    assert abs(by_prec["fp32"]["ece_mean"] - 0.25) < 1e-12


def test_generator_writes_two_balanced_tables(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(_report()), encoding="utf-8")
    out = tmp_path / "out.tex"
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "E9_parity",
                                                 "appendix.py"),
                    "--reports", str(path), "--out", str(out)],
                   check=True, capture_output=True)
    tex = out.read_text(encoding="utf-8")
    assert tex.count("\\begin{table}") == 2
    assert tex.count("\\end{table}") == 2
    assert tex.count("\\begin{tabular}") == tex.count("\\end{tabular}")
    assert "tab:precision-ece" in tex
    assert "0,0153" in tex
    assert "refus\\'e" in tex
