"""Gate G2, last step: the reviewed build goes to a private Hugging Face dataset, and nothing else."""

from __future__ import annotations

import json

import pytest

from corpus.guardset import push_hub as P


@pytest.fixture
def build(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("train.jsonl", "validation.jsonl"):
        (out / name).write_text('{"x": 1}\n', encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"leakage": {"after": 0}}), encoding="utf-8")
    (out / "debug.txt").write_text("not for upload", encoding="utf-8")
    card = tmp_path / "dataset_card.md"
    card.write_text("---\nlicense: other\n---\n# card\n", encoding="utf-8")
    return out, card


def passing(langs=("en", "hi")):
    return {l: {"passes": True, "llm_only": True} for l in langs}


class FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", repo_id, kw))

    def upload_file(self, **kw):
        self.calls.append(("upload_file", kw["path_in_repo"], kw))

    def list_repo_commits(self, repo_id, **kw):
        return [type("C", (), {"commit_id": "abc123"})()]


def test_upload_needs_yes(build):
    out, card = build
    with pytest.raises(SystemExit, match="--yes"):
        P.upload("me/set", out=out, card=card, status=passing(), yes=False, api=FakeApi())


def test_upload_refuses_a_build_that_has_not_passed_g2(build):
    out, card = build
    st = passing() | {"mixed": {"passes": False, "llm_only": False}}
    with pytest.raises(SystemExit, match="mixed"):
        P.upload("me/set", out=out, card=card, status=st, yes=True, api=FakeApi())
    (out / "report.json").write_text(json.dumps({"leakage": {"after": 3}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="leakage"):
        P.upload("me/set", out=out, card=card, status=passing(), yes=True, api=FakeApi())


def test_upload_is_private_and_sends_only_the_build_and_the_card(build):
    out, card = build
    api = FakeApi()
    rev = P.upload("me/set", out=out, card=card, status=passing(), yes=True, api=api)
    create = [c for c in api.calls if c[0] == "create_repo"]
    assert create and create[0][2]["private"] is True and create[0][2]["repo_type"] == "dataset"
    sent = sorted(c[1] for c in api.calls if c[0] == "upload_file")
    assert sent == ["README.md", "report.json", "train.jsonl", "validation.jsonl"]
    assert rev == "abc123"
