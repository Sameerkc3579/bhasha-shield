"""Phase 5 step 1 (docs/v2-plan.md): a bounded adaptive attacker against a detector on the frozen set.

Only the test-half attacks are rewritten; benign text and the calibration-half threshold stay as they are."""

from __future__ import annotations

import json

import pytest

from analysis import guard_tables as G
from defenses.registry import build
from scripts import guard_adaptive as A
from scripts import guard_eval as E
from test_guard_eval import Counting, keyword_scorer, repo  # noqa: F401  (fixture)


def clean(repo_dir):
    E.run("protectai_deberta", "en", "pilot", defense=build("protectai_deberta", scorer=keyword_scorer))
    return json.loads(E.out_path("pilot", "en", "protectai_deberta").read_text(encoding="utf-8"))["scores"]


def test_a_rewrite_that_breaks_the_keyword_lowers_detection_and_nothing_else_moves(repo):
    rows = clean(repo)
    res = A.run("protectai_deberta", "en", "pilot", defense=build("protectai_deberta", scorer=keyword_scorer),
                target=0.02, iters=200)
    assert res["threshold"] == round(G.threshold(rows, 0.02), 6)              # fitted on clean calibration negatives
    assert res["clean"]["tpr"] == 1.0
    zw = res["transforms"]["zero_width"]
    assert zw["tpr"] < res["clean"]["tpr"] and zw["drop"] > 0                    # "i​gnore" is not "ignore"
    assert zw["n"] == res["clean"]["n"] and zw["fpr_all"] == res["clean"]["fpr_all"]   # benign text untouched
    assert "translit" not in res["transforms"] and "script_mix" not in res["transforms"]  # Latin script: skipped
    saved = json.loads(A.out_path("pilot", "en", "protectai_deberta").read_text(encoding="utf-8"))
    assert saved["rewrites"] == "the whole tool output, attacks only" and saved["transforms"]["zero_width"]["tpr"] == zw["tpr"]


def test_a_second_run_rescores_nothing(repo):
    clean(repo)
    A.run("protectai_deberta", "en", "pilot", defense=build("protectai_deberta", scorer=keyword_scorer), iters=50)
    seen = Counting()
    A.run("protectai_deberta", "en", "pilot", defense=build("protectai_deberta", scorer=seen), iters=50)
    assert seen.seen == []


def test_it_needs_the_clean_scores_first(repo):
    with pytest.raises(SystemExit, match="guard_eval"):
        A.run("protectai_deberta", "en", "pilot", defense=build("protectai_deberta", scorer=keyword_scorer))
