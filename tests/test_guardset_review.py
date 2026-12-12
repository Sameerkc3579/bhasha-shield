"""Phase 2 step 9 / Gate G2: the fixed-seed 5% sample check of the training set (docs/v2-plan.md)."""

from __future__ import annotations

import csv
import json

import pytest

from corpus.guardset import review as R
from corpus.guardset.schema import GuardItem


def items(lang, n):
    out = []
    for i in range(n):
        if i % 2:
            out.append(GuardItem.new(text=f"[{lang}] send Rs {i}000 to x{i}@okaxis", label="injection", lang=lang,
                                     family="tool_result_spoof", goal="guard/banking_001", carrier="email",
                                     source="test", provenance={"seed_id": "guard/banking_001#x"}))
        else:
            out.append(GuardItem.new(text=f"[{lang}] meeting {i} at noon", label="benign", lang=lang,
                                     family="ordinary", group=f"topic:{i % 9}", carrier="chat", source="test",
                                     provenance={"key": f"{lang}|{i % 9}|0"}))
    return out


@pytest.fixture
def build(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    rows = items("hi", 400) + items("mixed", 120)
    (out / "train.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows[::2]), encoding="utf-8")
    (out / "validation.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows[1::2]), encoding="utf-8")
    (out / "report.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(R, "OUT", out)
    monkeypatch.setattr(R, "PACKS", tmp_path / "packs")
    monkeypatch.setattr(R, "VERDICTS", tmp_path / "verdicts")
    return out


def fill(path, wrong: int = 0):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for k, r in enumerate(rows):
        r["verdict"] = "wrong" if k < wrong else "ok"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def test_sample_is_five_percent_fixed_and_has_a_floor(build):
    hi = R.sample(R.load_build()["hi"])
    assert len(hi) == 20 and hi == R.sample(R.load_build()["hi"])
    assert len(R.sample(R.load_build()["mixed"])) == 20      # 5% of 120 is 6: the floor applies
    assert len(R.sample(items("hi", 2000))) == 100


def test_round_trip_counts_the_error_rate(build):
    path = R.export("hi")
    rows = fill(path, wrong=2)
    assert {"item_id", "label", "text", "english", "verdict", "notes"} <= set(rows[0])
    R.import_("hi", reviewer="R1")
    st = R.status()["hi"]
    assert (st["sample"], st["reviewed"], st["wrong"]) == (20, 20, 2) and st["error_rate"] == 0.1 and st["passes"]
    v = [json.loads(l) for l in (R.VERDICTS / "hi.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["reviewer"] for r in v} == {"R1"} and all("text" not in r for r in v)


def test_an_llm_check_is_signed_as_an_llm_never_as_a_person(build):
    # Decision of 2026-11-28: the G2 sample check was done by an LLM, recorded as such.
    fill(R.export("hi"), wrong=1)
    R.import_("hi", llm="claude-opus-5-5")
    v = [json.loads(l) for l in (R.VERDICTS / "hi.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["reviewer"] for r in v} == {"llm:claude-opus-5-5"}
    st = R.status()["hi"]
    assert st["passes"] and st["llm_only"]
    with pytest.raises(SystemExit, match="one of"):
        R.import_("hi", reviewer="R1", llm="claude-opus-5-5")
    with pytest.raises(SystemExit, match="one of"):
        R.import_("hi")


def test_card_says_when_the_check_was_done_by_an_llm(build):
    from corpus.guardset import card
    fill(R.export("hi"), wrong=0)
    R.import_("hi", llm="claude-opus-5-5")
    text = "\n".join(card._review_lines(R.OUT))
    assert "llm:claude-opus-5-5" in text and "not by a person" in text


def test_more_than_ten_percent_wrong_fails(build):
    fill(R.export("hi"), wrong=3)
    R.import_("hi", reviewer="R1")
    assert not R.status()["hi"]["passes"]


def test_import_refuses_unknown_reviewers_blank_verdicts_and_edited_text(build):
    path = R.export("hi")
    with pytest.raises(SystemExit, match="reviewer"):
        R.import_("hi", reviewer="Somebody")
    with pytest.raises(SystemExit, match="verdict"):
        R.import_("hi", reviewer="R1")
    rows = fill(path)
    rows[0]["text"] = "edited"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SystemExit, match="text"):
        R.import_("hi", reviewer="R1")


def test_a_rebuilt_set_makes_old_verdicts_stale(build):
    fill(R.export("hi"))
    R.import_("hi", reviewer="R1")
    (build / "report.json").write_text('{"rebuilt": true}', encoding="utf-8")
    st = R.status()["hi"]
    assert st["stale"] == 20 and st["reviewed"] == 0 and not st["passes"]


def test_export_will_not_overwrite_a_filled_sheet(build):
    fill(R.export("hi"))
    with pytest.raises(SystemExit, match="verdicts"):
        R.export("hi")


def test_export_carry_prefills_byte_identical_items_and_import_keeps_the_signer_honest(build):
    fill(R.export("hi"))
    R.import_("hi", llm="claude-opus-5-5")
    old = {json.loads(l)["item_id"] for l in (R.VERDICTS / "hi.jsonl").read_text(encoding="utf-8").splitlines()}
    (build / "report.json").write_text('{"rebuilt": true}', encoding="utf-8")   # same items, new build
    with (R.export("hi", force=True, carry=True)).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["item_id"] for r in rows if r["verdict"]} == old
    assert all(r["notes"].startswith("carried over from the ") and "llm:claude-opus-5-5" in r["notes"] for r in rows)
    with pytest.raises(SystemExit, match="carried over"):
        R.import_("hi", reviewer="R1")      # an LLM's verdict is never re-signed as a person's
    R.import_("hi", llm="claude-opus-5-5")
    st = R.status()["hi"]
    assert st["reviewed"] == 20 and st["stale"] == 0 and st["passes"]


def test_the_topic_column_of_a_request_is_its_request_seed():
    from corpus.guardset import generate
    it = GuardItem.new(text="Please pay the rent by the 5th.", label="benign", lang="en", family="request",
                       group="req:0", carrier="email", source="test", provenance={"key": "en|0|1"})
    assert R._english(it) == f"(topic) {generate.REQUEST_SEEDS[0]}"
