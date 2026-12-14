"""Upload the reviewed training set to a private Hugging Face dataset (docs/v2-plan.md, Gate G2).

    python -m corpus.guardset.push_hub --repo <user>/bhasha-shield-guardset --yes

Sends `corpus/guardset/out/{train,validation}.jsonl`, `report.json` and `hf/dataset_card.md` (as the
repo's README) and nothing else. Refuses unless every language's sample check passes for this build
and the leakage audit left nothing above its threshold. Uploading publishes outside this machine, so it
needs `--yes`; the repo is created **private**. Prints the commit to pin in the training notebook
(`DATASET_REVISION`) and the sha256 of `report.json` (`EXPECTED_REPORT_SHA`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from corpus.guardset import review
from corpus.guardset.build import OUT

CARD = Path("hf/dataset_card.md")
FILES = ("train.jsonl", "validation.jsonl", "report.json")


def upload(repo: str, *, out: Path = OUT, card: Path = CARD, status: dict | None = None, yes: bool = False,
           api=None) -> str:
    if not yes:
        raise SystemExit("uploading publishes outside this machine: pass --yes")
    st = review.status() if status is None else status
    failing = [lang for lang, s in st.items() if not s["passes"]]
    if not st or failing:
        raise SystemExit(f"Gate G2 sample check not passed for: {', '.join(failing) or 'any language'}")
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    if rep.get("leakage", {}).get("after") != 0:
        raise SystemExit(f"leakage audit left {rep.get('leakage', {}).get('after')} items above the threshold")
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for name in FILES:
        api.upload_file(path_or_fileobj=str(out / name), path_in_repo=name, repo_id=repo, repo_type="dataset",
                        commit_message=f"training set: {name}")
    api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo, repo_type="dataset",
                    commit_message="dataset card")
    return api.list_repo_commits(repo, repo_type="dataset")[0].commit_id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Hugging Face dataset id, created private")
    ap.add_argument("--yes", action="store_true", help="really upload (publishes outside this machine)")
    a = ap.parse_args(argv)
    rev = upload(a.repo, yes=a.yes)
    print(f"uploaded to https://huggingface.co/datasets/{a.repo} (private)")
    print(f"DATASET_REVISION    = \"{rev}\"")
    print(f"EXPECTED_REPORT_SHA = \"{hashlib.sha256((OUT / 'report.json').read_bytes()).hexdigest()}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
