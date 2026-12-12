# Anonymous review copies (v2 Phase 6 step 3)

SAIS '27 is double-blind: the PDF, its metadata and every link in it must not show the author's name, accounts or
institute. This page says how the review copies are made and checked. It names nobody: the identifying terms live in
a file outside the repository (`~/.anon_terms`, one per line), read by `scripts/anon_check.py`.

## The check

```
python -m scripts.anon_check --terms-file ~/.anon_terms paper            # the paper sources: must print 0 hits
python -m scripts.anon_check --terms-file ~/.anon_terms --tracked        # every tracked file: what the mirror must replace
```

Then, once the PDF is built (Overleaf), check its text and metadata too (title, author, creator, producer fields).

**State on 2026-12-12.** Paper sections: no hits (only the paper's own local notes, `paper/README.md`, which is not
submitted). Tracked files: hits in 29 files, of three kinds:

| Kind | Where | What the mirror does |
|---|---|---|
| The author's full name as reviewer or creator | `corpus/provenance.jsonl` and `corpus/goals/*` (v1 `verified_by`), `corpus/attacks.py`, `RESULTS.md`, `DATASHEET.md`, `LICENSE`, `corpus/LICENSE`, `corpus/reviewers.json` | replace the full name with "Anonymous" (and the reviewer code stays R1) |
| Account handles | `notebooks/*.ipynb` (GitHub URL), `guard/dataset_pin.json` (Hugging Face dataset repo) | replace both handles; the dataset link in the paper points to an anonymous copy instead |
| The first name alone | `docs/v2-plan.md`, `RESULTS.md` (who decided what), two test files | replace in docs; the tests only check that cards do *not* contain it |

**One exception, a decision for R1:** the frozen test set's benign item `benign_hw_0047` (a carpool message, in all
four languages) uses the author's first name as a character. The frozen files cannot change (their SHA-256 is pinned),
so the mirror should **not** replace the first name on its own: replace the full name and the handles only, and edit
the first name by hand in the docs above. A common first name inside one fictional message is unlikely to identify
anyone, but R1 decides whether that is acceptable.

## The copies

1. **Code and data:** an anonymized mirror of the GitHub repository, e.g. Anonymous GitHub
   (`anonymous.4open.science`), with the replacement terms from the table. Check the mirror's file list against the
   tracked-file hits above.
2. **Dataset and model:** the Hugging Face dataset is private under the author's account; the review copy needs a
   link that shows no account name (an anonymous account or the mirror holding the files). The guard model likewise.
3. **The paper:** `\author{}` is anonymous, v1 is cited in the third person, and every link in it is one of the
   anonymous ones. Re-run the check before each upload.
