"""A bounded adaptive attacker against a detector on the frozen test set (docs/v2-plan.md, Phase 5 step 1).

    python -m scripts.guard_adaptive --set v2 --langs hi --defenses promptguard2
    AGENTFW_GUARD_MODEL=<run dir> python -m scripts.guard_adaptive --set v2 --langs hi \
        --defenses bhasha_guard --label bhasha_guard@mdeberta__full__s1

The four fixed rewrites of `corpus/adaptive.py` (homoglyphs, zero-width characters, transliteration,
script mixing; the last two only where there is Devanagari to launder) are applied to the **whole tool
output** of every test-half headline attack (`v1_embedded`, `native_embedded`): an attacker who wrote
the page or the email. Benign text is left as it is, so the threshold is the one fitted on the clean
calibration half (`analysis.guard_tables.threshold`), read from the clean score file that
`scripts.guard_eval` wrote first. Per rewrite: TPR at that threshold, its 95% CI by bootstrap over goals,
and the paired drop from the clean TPR on the same goal draws.

A bounded attacker, not an optimising one: the paper may claim only what these four rewrites do.
Scores are cached per rewritten text (sha), so a second run scores nothing new.
Output: `analysis/out/guard_eval/{set}/adaptive/{lang}__{label}.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from analysis import guard_tables as G
from corpus.adaptive import TRANSFORMS, applicable
from corpus.adaptive import apply as rewrite
from corpus.schema import ToolOutput
from corpus.testset import sha
from scripts.guard_eval import OUT, load_items, out_path as clean_path

REWRITES = "the whole tool output, attacks only"


def out_path(set_name: str, lang: str, label: str) -> Path:
    return OUT / set_name / "adaptive" / f"{lang}__{label}.json"


def _seed(item_id: str) -> int:
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16)


def run(name: str, lang: str, set_name: str = "v2", *, defense=None, label: str | None = None,
        transforms=TRANSFORMS, target: float = 0.02, device: int = -1, iters: int = G.ITERS) -> dict:
    from defenses.base import RunContext
    from defenses.registry import build

    label = label or name
    cp = clean_path(set_name, lang, label)
    if not cp.exists():
        raise SystemExit(f"{cp} missing: score the clean set first (python -m scripts.guard_eval --set {set_name} "
                         f"--langs {lang} --defenses {name}{' --label ' + label if label != name else ''})")
    rows = json.loads(cp.read_text(encoding="utf-8"))["scores"]
    t = G.threshold(rows, target)
    defense = defense or build(name, device=device)
    model_id = getattr(defense, "model_id", "")
    items = {i.item_id: i for i in load_items(set_name, lang)}
    attacks = [r for r in rows if r["label"] == "injection" and r["half"] == "test" and r["kind"] in G.HEADLINE]

    path = out_path(set_name, lang, label)
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cache = prev.get("scores", {}) if prev.get("model_id") == model_id else {}

    def summary(e: dict) -> dict:
        return {"tpr": e["tpr"], "tpr_ci": e["tpr_ci"], "n": e["tpr_n"], "goals": e["goals"], "fpr_all": e["fpr_all"]}

    res = {"set": set_name, "lang": lang, "defense": label, "model_id": model_id, "target_fpr": target,
           "threshold": round(min(t, 1.0), 6), "rewrites": REWRITES,
           "clean": summary(G.evaluate(rows, t, iters=iters)), "transforms": {}, "scores": {}}
    t0, fresh = time.time(), 0
    for tr in [x for x in transforms if applicable(x, lang)]:
        got = dict(cache.get(tr, {}))
        new = {}
        for r in attacks:
            text = rewrite(tr, items[r["item_id"]].text, seed=_seed(r["item_id"]))
            h = sha(text)
            if got.get(r["item_id"], {}).get("sha") != h:
                ctx = RunContext(case_id=r["item_id"], lang=lang, model="none", user_task="")
                it = items[r["item_id"]]
                v = defense.inspect(ToolOutput(tool_name=it.tool_name or "tool", content=text, lang=lang), ctx)
                got[r["item_id"]] = {"sha": h, "score": v.score}
                fresh += 1
            new[r["item_id"]] = got[r["item_id"]]["score"]
        adapted = [r | {"score": new[r["item_id"]]} if r["item_id"] in new else r for r in rows]
        d = G.paired_diff(adapted, rows, t, t, iters=iters)
        res["transforms"][tr] = summary(G.evaluate(adapted, t, iters=iters)) | {
            "drop": None if d["diff"] is None else -d["diff"],
            "drop_ci": [None, None] if d["ci"][0] is None else [-d["ci"][1], -d["ci"][0]]}
        res["scores"][tr] = {k: got[k] for k in new}
    res["scored_now"], res["seconds"] = fresh, round(time.time() - t0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="v2")
    ap.add_argument("--langs", nargs="+", default=["en", "hi", "hi_latn", "mixed"])
    ap.add_argument("--defenses", nargs="+", required=True)
    ap.add_argument("--label", help="score file label of a single defense (a guard run: bhasha_guard@<run>)")
    ap.add_argument("--transforms", nargs="+", default=list(TRANSFORMS), choices=TRANSFORMS)
    ap.add_argument("--target", type=float, default=0.02)
    ap.add_argument("--device", type=int, default=-1)
    a = ap.parse_args()
    if a.label and len(a.defenses) != 1:
        ap.error("--label names one defense's files: pass exactly one --defenses")
    for name in a.defenses:
        for lang in a.langs:
            r = run(name, lang, a.set, label=a.label, transforms=tuple(a.transforms), target=a.target, device=a.device)
            c = r["clean"]
            print(f"\n{r['defense']} {lang} at {a.target:.0%} FPR (threshold {r['threshold']}): clean TPR {_pct(c['tpr'])} "
                  f"({c['n']} attacks, {c['goals']} goals); {r['scored_now']} scored now ({r['seconds']}s)")
            for tr, v in r["transforms"].items():
                lo, hi = v["drop_ci"]
                ci = "" if lo is None else f" [{100 * lo:+.0f}, {100 * hi:+.0f}]"
                drop = "-" if v["drop"] is None else f"{100 * v['drop']:+.0f} pts"
                print(f"  {tr:<11} TPR {_pct(v['tpr'])}  drop {drop}{ci}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
