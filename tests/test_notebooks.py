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
    # 2026-12-12: seed 1's weights were lost; the notebook now retrains it once as muril_a2r, keeping its weights
    assert 'MODELS    = ["muril_a2r"]' in src and "SEEDS     = [1]\n" in src and "KEEP_WEIGHTS_SEEDS = [1]" in src
    assert (ROOT / "guard/configs/muril_a2r.yaml").exists()
    assert 'json.load(open("guard/dataset_pin.json"))' in src
    assert "c668803e" not in src   # the first attempt's revision lives in the pin's history, not here
    pin = json.loads((ROOT / "guard/dataset_pin.json").read_text(encoding="utf-8"))
    assert {"repo", "revision", "report_sha256"} <= set(pin)
    assert (ROOT / "guard/configs/muril_a2.yaml").exists()


def test_grid_notebook_uses_the_retrained_guard_and_fits_its_thresholds_if_missing():
    src = _code("agent_grid_v2_colab.ipynb")
    assert 'GUARD_RUN  = ""' in src and "if GUARD_RUN:" in src   # 2026-12-13: no guard (weights lost twice)
    assert "if GUARD_KEY not in th:" in src and "agentfw_guard/results/{GUARD_RUN}" in src
    assert '"--g3", *A2' in src   # the retrain's thresholds are fitted, but G3 is not re-checked on it


def test_grid_notebook_is_the_shorter_grid_of_2026_12_12():
    src = _code("agent_grid_v2_colab.ipynb")
    assert 'return ["undefended", *(["bhasha_guard"] if GUARD_RUN else []), PG2[lang], "sandwich"]' in src
    assert '"--classifier-device", "cpu"]' in src and "GPU_UTIL   = 0.95" in src   # GPU classifiers did not fit
    assert "FALLBACK_MODEL = None" in src and "No fallback in v2" in src            # never the 7B
