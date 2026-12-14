"""ProtectAI DeBERTa-v3 prompt-injection classifier (v2) -- the English-only baseline.

Trained on English data only (per its model card), so it is the clean test of
the paper's FPR question: an English-calibrated detector shipped unchanged to
Hindi, romanized Hindi and Bengali tool output. Ungated; Apache-2.0.

Labels: SAFE / INJECTION.
"""

from __future__ import annotations

from defenses.classifiers.hf import HFClassifier


class ProtectAIDeberta(HFClassifier):
    name = "protectai_deberta"
    model_id = "protectai/deberta-v3-base-prompt-injection-v2"
    positive_label = "INJECTION"
    REVISION = "90c9989b1a342275dd0d1a95aad283c04e075671"   # the only snapshot in the laptop cache (2026-12-07): what the v2 baselines scored
