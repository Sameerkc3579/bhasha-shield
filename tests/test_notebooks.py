"""The Colab notebooks of the second guard attempt (docs/v2-plan.md, decision 2026-12-06).

What must hold: both notebooks are valid JSON; the generation notebook runs only the new `requests`
stage (the first attempt's texts are never re-sent); the training notebook trains `muril_a2` only and
takes its training set from guard/dataset_pin.json, which it refuses while the pin is empty.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _code(name: str) -> str:
    nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_generation_notebook_runs_only_the_requests_stage():
    src = _code("guardset_colab.ipynb")
    assert 'STAGES     = ["requests", "assemble"]' in src and "for stage in STAGES:" in src
    assert "def stage_requests" in src   # refuses code on GitHub that predates the stage


def test_training_notebook_reads_the_pin_and_trains_the_second_attempt_only():
    src = _code("guard_train_colab.ipynb")
    assert 'MODELS    = ["muril_a2"]' in src
    assert 'json.load(open("guard/dataset_pin.json"))' in src
    assert "c668803e" not in src   # the first attempt's revision lives in the pin's history, not here
    pin = json.loads((ROOT / "guard/dataset_pin.json").read_text(encoding="utf-8"))
    assert {"repo", "revision", "report_sha256"} <= set(pin)
    assert (ROOT / "guard/configs/muril_a2.yaml").exists()
