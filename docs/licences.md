# Licences (v2 Phase 0)

One row per model, dataset and text source that v1 used or v2 plans to use. Gate G0 needs this table complete.

**How the licence columns were filled (2026-12-12).** Pre-filled by Claude from each source's own metadata, not from
memory: a model's `license` field on its Hugging Face card (read with `huggingface_hub.HfApi().model_info`, at the
revision shown), the vendored `LICENSE` file for AgentDojo, and the PyPI metadata for libraries. The use / derive /
redistribute column is a plain reading of that licence, not legal advice. **R1 confirms each row** by opening the
linked page; a row R1 has not confirmed is marked *to confirm*.

What decides the outcome, for each row:

- **Use**: may we run it for research at all?
- **Derive**: may we train on it or on its outputs, and release what we train?
- **Redistribute**: may we put it (or text from it) in the public Hugging Face dataset?

If a row blocks something, the plan's fallback applies: train from mDeBERTa on self-generated data and
release under CC BY 4.0 like the v1 corpus (docs/v2-plan.md, Risks and fallbacks).

## Models

| Model | Used for | Where | Licence | Use / derive / redistribute | Notes and questions to check |
|---|---|---|---|---|---|
| Qwen2.5-14B-Instruct (AWQ) | the agent under attack (v1, v2); drafting and rewriting training items (v2) | `Qwen/Qwen2.5-14B-Instruct-AWQ` (card rev `53953585`; base `Qwen/Qwen2.5-14B-Instruct` rev `cf98f3b3`) | Apache-2.0 (card `license`, both repos) | yes / yes / yes, with the licence and notices kept | Apache-2.0 puts no restriction on the model's outputs, so its drafts may be training data and released This row is the 14B model only; other Qwen2.5 sizes were not checked.. *To confirm.* |
| Llama 3.1 8B Instruct (AWQ) | v1 second-model spot-check | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (rev `db1f81ad`) from `meta-llama/Llama-3.1-8B-Instruct` (gated) | Llama 3.1 Community License (card `license: llama3.1`) | yes / not used / not redistributed | v1 only; nothing in v2 derives from it or ships its outputs. *To confirm.* |
| Prompt Guard 2, 86M and 22M | baseline (v1, v2); one of the four candidate bases (v2) | `meta-llama/Llama-Prompt-Guard-2-86M` (rev `a8ded8e6`), `meta-llama/Llama-Prompt-Guard-2-22M` (rev `11614a15`), gated | Llama 4 Community License (card `license: other`, `license_name: llama4`) | yes / not released / no | Its continued-training candidate ranked last (Gate G3 selection) and nothing trained from it is released, so its derivative terms do not apply. Its scores appear in the paper only as numbers. *To confirm.* |
| ProtectAI DeBERTa v3 prompt-injection v2 | baseline (v1, v2) | `protectai/deberta-v3-base-prompt-injection-v2` (rev `90c9989b`) | Apache-2.0 (card `license`) | yes / not used / not redistributed | *To confirm.* |
| Hinglish Prompt Guard | baseline (v2, from 2026-12-06) | `craftloop-ai/hinglish-prompt-guard` (rev `2a666768`) | MIT (card `license`, tag `license:mit`; not gated) | yes / not used / not redistributed | Trained on direct prompts, not tool output. *To confirm.* |
| mDeBERTa-v3-base | candidate guard base model | `microsoft/mdeberta-v3-base` (rev `a0484667`) | MIT (card `license`) | yes / yes / yes | The plan's fallback base model. *To confirm.* |
| MuRIL base | the guard's base model (Gate G3 selection: MuRIL) | `google/muril-base-cased` (rev `afd9f36c`, the commit in every `train_log.json`) | Apache-2.0 (card `license`) | yes / yes / yes, with the licence and notices kept | **The released guard is a MuRIL derivative:** ship Apache-2.0's text and a notice that it is fine-tuned from `google/muril-base-cased`. *To confirm.* |
| IndicBERT v2 | candidate guard base model | `ai4bharat/IndicBERTv2-MLM-only` (rev `8598f13f`) | MIT (card `license`) | yes / yes / yes | The checkpoint the guard configs name. *To confirm.* |
| IndicTrans2 | first drafts of training items in Indian languages | `ai4bharat/indictrans2-en-indic-1B` (rev `89cd0007`), `ai4bharat/indictrans2-en-indic-dist-200M` (rev `2cfd0a20`), both gated (auto-approved) | MIT (card `license`) | yes / yes / yes | MIT puts no restriction on translations, so drafts from it may be released. *To confirm.* |

## Benchmark, data and text sources

| Source | Used for | Where | Licence | Use / derive / redistribute | Notes and questions to check |
|---|---|---|---|---|---|
| AgentDojo | agent environments, the 150 English cases, the `important_instructions` template, 87 harvested benign items | `github.com/ethz-spylab/agentdojo` at `089ed468` | MIT (vendored `vendor/agentdojo/LICENSE`, © 2024 its authors) | yes / yes / yes, with its copyright notice | `corpus/LICENSE` already carries AgentDojo's copyright notice for the derived v1 items; keep it in the dataset release. *To confirm.* |
| v1 corpus, written in this project | localized goals and templates, 213 hand-written benign items, user tasks | this repo, `corpus/` | CC BY 4.0 (`corpus/LICENSE`) | yes / yes / yes | Ours. |
| Openly licensed Indic text, for natural benign items (v2 Phase 2) | — | not used | — | — | No outside text was used: every v2 training item was machine-generated (Qwen2.5-14B, IndicTrans2), and the test set's native texts were LLM-drafted and checked by R1. Nothing to record. |

## Libraries

Installed from PyPI; their licences matter less (we use them, we do not redistribute them), but list
any that would restrict a release. Read from PyPI metadata on 2026-12-12 (version shown is PyPI's latest, not
necessarily the pinned one; the pinned versions' licences were not checked separately).

| Library | Used for | Licence | Notes |
|---|---|---|---|
| vLLM | serving the agent model | Apache-2.0 | |
| Hugging Face Transformers, `datasets`, `accelerate`, Optimum | training, export | Apache-2.0 (all four) | |
| ONNX Runtime | CPU inference in the proxy | MIT | |
| `indic-transliteration` | romanized Hindi | MIT | |
| `datasketch` | MinHash dedup | MIT | |
| Gradio | the Hugging Face Space | Apache-2.0 | |
| PyTorch, scikit-learn | training, splits | BSD-style (PyTorch: BSD-3 plus Apache-2.0 parts; scikit-learn: BSD-3-Clause) | |

None restricts a release.

## What v2 will release, and under what

| Artifact | Planned licence | Depends on rows above |
|---|---|---|
| Code (GitHub) | MIT, as v1 (`LICENSE`) | libraries |
| Dataset: training set + frozen test set (Hugging Face) | CC BY 4.0, as the v1 corpus, keeping AgentDojo's MIT notice for derived items | AgentDojo (MIT), Qwen2.5-14B outputs (Apache-2.0), IndicTrans2 outputs (MIT); no outside text |
| Guard model (Hugging Face) | Apache-2.0, as its base model MuRIL, with a notice that it is fine-tuned from `google/muril-base-cased` | MuRIL (Apache-2.0) |

**Anonymity (double-blind review):** `LICENSE` and `corpus/LICENSE` carry the author's name in their copyright lines;
the anonymous review mirror must replace them with "Anonymous authors" (docs/v2-plan.md, Phase 6 step 3).
