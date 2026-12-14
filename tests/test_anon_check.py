"""Phase 6 step 3: nothing in the review copy may name the author (docs/v2-plan.md). The terms come from a file
outside the repository, so the check itself never names anyone."""

from __future__ import annotations

from scripts import anon_check as A


def test_terms_file_skips_blanks_and_comments(tmp_path):
    f = tmp_path / "terms"
    f.write_text("# my identifiers\nAlice Example\n\n  example-lab  \n", encoding="utf-8")
    assert A.read_terms(f) == ["Alice Example", "example-lab"]


def test_finds_every_term_case_insensitively_with_line_numbers(tmp_path):
    (tmp_path / "a.tex").write_text("intro\nby alice example, Example-Lab\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("x = 1\n", encoding="utf-8")
    hits = A.scan([tmp_path / "a.tex", tmp_path / "b.py"], ["Alice Example", "example-lab"])
    assert [(h.path.name, h.line, h.term) for h in hits] == [("a.tex", 2, "Alice Example"), ("a.tex", 2, "example-lab")]


def test_binary_and_unreadable_files_are_skipped_not_fatal(tmp_path):
    (tmp_path / "w.bin").write_bytes(b"\x00\x01Alice Example\xff")
    assert A.scan([tmp_path / "w.bin", tmp_path / "missing.txt"], ["Alice Example"]) == []


def test_main_fails_on_any_hit_and_passes_when_clean(tmp_path, capsys):
    terms = tmp_path / "terms"
    terms.write_text("Alice Example\n", encoding="utf-8")
    d = tmp_path / "paper"
    d.mkdir()
    (d / "main.tex").write_text("\\author{Anonymous}\n", encoding="utf-8")
    assert A.main(["--terms-file", str(terms), str(d)]) == 0
    (d / "intro.tex").write_text("Alice Example wrote this\n", encoding="utf-8")
    assert A.main(["--terms-file", str(terms), str(d)]) == 1
    out = capsys.readouterr().out
    assert "intro.tex:1" in out and "1 hit" in out


def test_no_terms_is_an_error_not_a_silent_pass(tmp_path):
    terms = tmp_path / "terms"
    terms.write_text("# nothing yet\n", encoding="utf-8")
    assert A.main(["--terms-file", str(terms), str(tmp_path)]) == 2
