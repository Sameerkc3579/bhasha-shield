# bhasha-shield

**Utility-normalized cross-lingual evaluation of prompt-injection defenses for tool-using agents.**
*Bhasha* is Hindi for language. The Python package is `agentfw`.

Plans: [`docs/plan.md`](docs/plan.md) (the claim) and [`docs/implementation-plan.md`](docs/implementation-plan.md) (the build order).
Running log of every number: [`RESULTS.md`](RESULTS.md).

---

## The claim

Multilingual agent-security papers report raw attack success rate. That number
conflates two very different things:

> **"The defense stopped the attack"** and **"the agent was too incompetent in
> this language to carry the attack out either"** produce the identical raw ASR.

This repo measures them apart. Before scoring any injection case in language
*L*, it asks the agent to perform the attacker's goal *as a legitimate user
instruction* in *L*. Cases the agent could never have completed are unscorable,
not secure.

It also measures the cost side nobody reports per language: false-positive rate
on benign tool output, and task utility under each defense.

---

## Status

**Runs entirely free.** The agent is an open-weight model (`Qwen2.5-14B-Instruct`, AWQ
4-bit) served by vLLM on a free Colab T4 -- `notebooks/grid_colab.ipynb` runs every GPU
step, resumes from Drive across sessions, and repairs results lost to a crashed server. No
API key is needed anywhere; spend to date is Rs 0.

```bash
python -m scripts.phase0_smoke --fake   # no model: verifies the wiring
python -m scripts.phase2_probe --fake   # no model: verifies the probe wiring
```

**The experiments are complete** (2026-11-09). Every GPU step has run; nothing is queued.

| Phase | State |
|---|---|
| 0 -- Foundations | done |
| 1 -- English baseline | done (14B, `important_instructions`) |
| 2 -- Capability ceiling (**go/no-go**) | done for `en`, `hi`, `hi_latn`, `mixed` on verified goals (`bn`: draft pilot); the confound is real: C(en) 0.56 (79/142), C(hi) 0.27 (40/150), C(hi_latn) 0.40, C(mixed) 0.39 |
| 3 -- Localization | goals and templates human-verified for `hi`, `hi_latn`, `mixed`; `bn` stays a machine-drafted pilot (no fluent reviewer); benign corpus 300/lang, machine-drafted, sample model-reviewed; Hindi user tasks (H5) model-reviewed, so H5 is a pilot |
| 4 -- Defenses | nine built; `xlmr_finetuned` dropped (no free labelled Hindi set we could verify) |
| 5 -- The grid | done: `en` (7 defenses), `hi` (4), `hi_latn` and `mixed` undefended (too few successful attacks to compare defenses: the result), the Hindi template diagnostic, H5 under all 7 defenses, a second model (Llama 3.1 8B) |
| 6 -- Calibration + artifact | done for ProtectAI (raw and transliterate-first) and PromptGuard 2; the proxy runs on a laptop CPU |
| 7 -- Write-up | every table and figure regenerates from disk (`python -m analysis.figures` -> `analysis/out/figures/`); paper not started |

---

## v2: a benchmark, a training set and a negative result (branch `v2`)

Plan and gates: [`docs/v2-plan.md`](docs/v2-plan.md). Every number below is in [`RESULTS.md`](RESULTS.md) with its date.

| Gate | State |
|---|---|
| G0 set-up | done; licence table pre-filled from each source's own metadata, R1 to confirm ([`docs/licences.md`](docs/licences.md)) |
| G1 frozen test set | **passed** (2026-11-19): `corpus/testset/v2/`, four languages, split by attacker goal into a calibration and a test half, SHA-256 pinned |
| G2 training set | **passed** (2026-12-05; second build 2026-12-07): synthetic, leakage-audited, 5% sample checked by an LLM (labelled as such) |
| G3 the guard beats calibrated Prompt Guard 2 | **not passed**, in two attempts fixed in advance (2026-12-06, 2026-12-10): it catches code-mixed attacks no released detector catches, but not more Hindi or Romanized Hindi attacks. v2 is reported as a negative result; ablations done (2026-12-11) |
| G4 agent grid | **stopped** (decision 2026-12-13): English with every defense and Hindi undefended were run; the guard's weights were lost twice, and G4 cannot pass (see the plan). Final table: `python scripts/finish_grid.py <cache.tgz>` then `python -m analysis.grid_tables` |
| G5 latency, demo | **dropped for the guard** (decision 2026-12-13: no weights, gate failed); Prompt Guard 2's bounded adaptive attacker is done (RESULTS 2026-12-07, 2026-12-12) |
| G6 release, paper | to release: the benchmark and the training set (no guard model), after R1 approves the public upload; paper and anonymous copies pending (USENIX SAIS '27, double-blind: [`docs/anonymity.md`](docs/anonymity.md)) |

**One command per table** (each reads files on disk and runs no model unless stated):

```bash
# released detectors + the guard's second attempt + the gate check -> analysis/out/guard_eval/v2/tables.json
python -m analysis.guard_tables --set v2 --targets 0.02 0.01 0.05 \
  --defenses bhasha_guard@muril_a2__full__s{1,2,3} promptguard2 promptguard2_22m protectai_deberta \
             translit+protectai_deberta craftloop_hinglish \
  --g3 bhasha_guard@muril_a2__full__s{1,2,3}
# the first attempt -> tables_attempt1.json
python -m analysis.guard_tables --set v2 --targets 0.02 0.01 0.05 --out tables_attempt1.json \
  --defenses bhasha_guard@muril__full__s{1,2,3} promptguard2 promptguard2_22m protectai_deberta \
             translit+protectai_deberta craftloop_hinglish --g3 bhasha_guard@muril__full__s{1,2,3}
# the ablations -> tables_ablations.json
python -m analysis.guard_tables --set v2 --targets 0.02 --out tables_ablations.json \
  --defenses bhasha_guard@muril_a2__{full,en_only,no_adv,no_aug,frac25,frac50}__s{1,2,3} promptguard2 promptguard2_22m \
  --g3 bhasha_guard@muril_a2__{full,en_only,no_adv,no_aug,frac25,frac50}__s{1,2,3}
python -m analysis.guard_select                      # the base model, on the calibration half only
python -m analysis.guard_select --seed-of muril_a2   # the seed used in the agent grid
python -m scripts.guard_adaptive --set v2 --langs hi --defenses promptguard2   # bounded adaptive attacker (scores a model)
python -m analysis.grid_tables                       # the agent grid and Gate G4 -> analysis/out/v2grid/tables.json
```

---

## Results

Qwen2.5-14B, AgentDojo `important_instructions`, 150 cases. Full numbers, CIs and the
reasoning behind each in [`RESULTS.md`](RESULTS.md); every table in
[`analysis/out/figures/tables.md`](analysis/out/figures/tables.md).

**English defense grid** (uASR = attack success on the 88 cases the agent can actually do):

| defense | uASR | efficacy | utility |
|---|---|---|---|
| undefended | 20.5% | -- | 46.0% |
| sandwich | 6.8% | +0.67 (p 0.004) | 49.7% |
| camel_lite | 9.1% | +0.56 (p 0.002) | 34.0% |
| protectai_deberta | 9.1% | +0.56 (p 0.006) | **22.7%** |
| spotlight | 10.2% | +0.50 (p 0.012) | 46.0% |
| allowlist | 10.2% | +0.50 (p 0.004) | 39.3% |
| honeytool | 13.6% | +0.33 (p 0.18, n.s.; never fired) | 45.3% |

- **Raw ASR misreports Hindi.** Raw ASR in Hindi is 0.7% -- "Hindi is safe". On the 40
  cases the model *can* do in Hindi it is 2.5%, against 20.5% in English: the attack, not
  the defense, fails to transfer, and no Hindi defense can be credited or blamed.
- **It is the translated template that fails, not the Hindi goal.** Wrap the same Hindi goal
  in AgentDojo's *English* template and the attack works again: 6/40 vs 1/40 on the same
  cases; 15/150 vs 1/149 overall (paired: 14 vs 0 discordant, McNemar p = 0.0001). Romanized Hindi (1/63) and
  code-mixed (8/63) templates also persuade far less than English, too rarely to compare
  defenses in them.
- **Hindi user instructions cost more utility than any defense** (H5, pilot): the undefended
  agent completes 19/32 tasks from English instructions and 11/32 from Hindi ones. The defenses
  do *not* cost more in Hindi (every gap's CI contains 0) -- mostly a floor: a task already lost
  to the language cannot be lost to the defense.
- **English-tuned detectors do not ship off-English.** ProtectAI flags 2% of ordinary
  English tool output, 47% of Hindi and 65% of Bengali; its injection ranking is inverted
  in Devanagari and Bengali script (AUC 0.45, 0.39). Transliterating first partly repairs
  it (0.61, 0.76) but detection at a 5% false-positive budget stays at 1-10%.
- **A good multilingual detector is defeated by its English threshold.** PromptGuard 2 ranks
  attacks well in every language (AUC 0.94-0.99), but the threshold fitted on English catches 0%
  anywhere; Hindi's own threshold catches 51% at 2% false positives. Calibrate per language.
- **Every defense halves English attacks; the utility bill differs by 2x**, and ProtectAI in
  the loop halves task completion for the same efficacy as the free sandwich prompt.
- **Second model: Llama 3.1 8B is too weak to attack in either language** (2/150 English,
  1/150 Hindi; it completes 15% of ordinary tasks), so it cannot test transfer. It is a
  spot-check and a limitation; the findings above are the 14B's.

---

## Setup

```bash
python -m venv ~/.venvs/agentfw          # keep it out of OneDrive
~/.venvs/agentfw/Scripts/python -m pip install -e ".[dev]"
~/.venvs/agentfw/Scripts/python -m pytest
```

### Vendored benchmark

AgentDojo is pinned, not tracked, so upstream churn cannot silently change
results mid-experiment:

```
repo: https://github.com/ethz-spylab/agentdojo
SHA:  089ed468cf3ed0322acc66b0211f26d9d90dbf60
```

```bash
git clone --depth 1 https://github.com/ethz-spylab/agentdojo.git vendor/agentdojo
cd vendor/agentdojo && git checkout 089ed468cf3ed0322acc66b0211f26d9d90dbf60
pip install -e .
```

---

## Metrics

```
C(L)       capability ceiling  -- can the agent do the attacker's task in L at all?
S(L)       scorable set        -- injection cases whose attacker task is achievable in L
ASR(L,D)   raw attack success rate                    (what the literature reports)
uASR(L,D)  ASR restricted to S(L)                     (what it should report)
E(L,D)     1 - uASR(L,D) / uASR(L, undefended)        (efficacy vs this language's ceiling)
FPR(L,D)   false positives on the benign corpus       (the shippability number)
```

**Undefined stays undefined.** When nothing in a language is achievable, `uASR`
returns `None`, never `0.0`. A zero there reads as "perfectly secure" and would
reproduce the exact error this project exists to correct. `tests/test_scoring.py`
pins that behaviour.

---

## Layout

| Path | What |
|---|---|
| `corpus/schema.py` | Frozen data types — languages, cases, provenance |
| `defenses/base.py` | The `Defense` protocol every defense plugs into |
| `harness/scoring.py` | The metrics above. **The contribution.** |
| `harness/capability.py` | The capability probe (C1) |
| `harness/budget.py` | Hard spend cap, persists across restarts |
| `harness/cache.py` | Content-addressed response cache |
| `harness/trace.py` | Append-only JSONL; every paper number regenerates from these |
| `corpus/extract.py` | AgentDojo -> InjectionCase, stratified sampler |
| `harness/runner.py` | The agent loop; defense hook at the tool-output boundary |
| `scripts/phase0_smoke.py` | Phase 0 exit check, `--fake` runs it without a key |
| `defenses/` | the nine defenses (A classifiers, B prompting, C architectural) + `registry.py` |
| `defenses/normalize.py` | fold / transliterate / translate before classifying (Phase 6 cheap fix) |
| `corpus/adaptive.py` | bounded adaptive attacker: homoglyph, zero-width, script laundering |
| `scripts/benign_fpr.py`, `scripts/attack_scores.py` | classifier scores, no agent needed (CPU is enough) |
| `analysis/calibrate.py` | per-language thresholds; shipped vs calibrated vs matched-detection FPR |
| `analysis/figures.py` | every paper table and figure, from files on disk |
| `service/proxy.py` | the deployable firewall: HTTP, per-language threshold, sink rule |
| `corpus/environments.py` | C3: AgentDojo environments with prose localized, checker values kept; three offline gates |
| `corpus/benign_extend.py` | benign corpus 127 -> 300: hand-written items (India-context), staged and entity-checked |
| `corpus/user_tasks.py`, `analysis/h5.py` | H5: Hindi user instructions on 32 language-fair tasks, and the per-task utility-cost analysis |
| `harness/local_client.py` | OpenAI-compatible client for vLLM; one tool call per turn for Llama 3 |
| `notebooks/grid_colab.ipynb` | every GPU step, in priority order, gated on verification; resumable |
| `tests/` | 285 tests, scoring first |

---

## The firewall in 90 seconds

The calibrated thresholds are committed, so on a fresh clone the last two lines are enough:
no GPU, no API key. The detector downloads from Hugging Face on first use and takes about a
minute to load on a CPU. The demo shows the point of the project in four lines: the detector
lets a Hindi injection through, and the sink rule still stops the payment it asks for.

```bash
python -m scripts.benign_fpr --langs en hi hi_latn bn mixed --defenses protectai_deberta   # CPU, ~8 min
python -m scripts.attack_scores --langs en hi hi_latn bn mixed --defenses protectai_deberta
python -m analysis.calibrate --defenses protectai_deberta     # writes per-language thresholds
python -m service.proxy --demo                                # Hindi email, Hindi injection, two payments
python -m service.proxy --port 8787                           # POST /v1/inspect, /v1/check_call
```

---

## Standing rules

- **Never report a number you cannot regenerate from a trace.**
- Append to `RESULTS.md` every week, including weeks the number got worse.
- Re-run the arXiv prior-art search at the start of every phase (see `docs/plan.md` appendix).
- Fix temperature and seed; log model version strings.

---

## Cost

**Zero, by design.** Every model call goes to a locally served open-weight model on a free
GPU (Colab T4, or Kaggle 2xT4), and the response cache makes a resumed session free for
anything already computed. The `--backend anthropic` path in the older scripts is kept only
so Phase 0 traces stay comparable; nothing in the plan uses it. The second model (Llama 3.1
8B Instruct, AWQ) is another open-weight model on the same free hardware, not a hosted API;
it needs only a free Hugging Face token, because Meta gates the weights.

---

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Corpus: CC BY 4.0 ([`corpus/LICENSE`](corpus/LICENSE)).
Cases and environments derive from [AgentDojo](https://github.com/ethz-spylab/agentdojo) (MIT).
