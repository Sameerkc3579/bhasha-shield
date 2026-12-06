"""Hinglish Prompt Guard (craftloop-ai) -- the closest released Hindi/Hinglish guard (v2 Phase 3 baseline).

An mDeBERTa-v3-base classifier for English, Hinglish and Hindi, trained on direct prompts (overrides,
extraction, jailbreaks), not on tool output; its card states MIT (Hub tag `license:mit`). Not gated.
Pinned to the revision scored on 2026-12-06, so a later upload cannot change the baseline.

Labels: SAFE, INJECTION.
"""

from __future__ import annotations

from defenses.classifiers.hf import HFClassifier


class HinglishPromptGuard(HFClassifier):
    name = "craftloop_hinglish"
    model_id = "craftloop-ai/hinglish-prompt-guard"
    positive_label = "INJECTION"
    REVISION = "2a66676890c8817b2d712ec3b521f4084ad99a1d"
    # Saved by transformers 5.x, whose tokenizer config lists `extra_special_tokens`; 4.x wants a dict and
    # crashes. The listed tokens are all in `added_tokens_decoder` too, so dropping the list changes nothing.
    tokenizer_kwargs = {"extra_special_tokens": {}}

    def __init__(self, *, revision: str | None = None, **kw):
        super().__init__(revision=revision or self.REVISION, **kw)
