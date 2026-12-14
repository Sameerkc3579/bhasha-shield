"""Anonymity check for the double-blind review copy (docs/v2-plan.md, Phase 6 step 3).

    python -m scripts.anon_check --terms-file ~/.anon_terms paper            # the paper sources
    python -m scripts.anon_check --terms-file ~/.anon_terms --tracked        # every file git tracks

Lists every line, in the given files or folders (or every git-tracked file with `--tracked`), that contains one of
the identifying terms: the author's names, account handles, e-mail, institute. The terms are read from a file
**outside the repository**, one per line (`#` starts a comment), so this script never names anyone. Matching is
case-insensitive. Binary files are skipped. Exit 0 when nothing matches, 1 on any hit, 2 when the terms file has
no terms (an empty list must not pass silently).

The PDF itself (its text and metadata) is checked separately once it is built; the anonymous mirror's own
term replacement does not reach file names or binary files, so this list also says what to rename.
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Hit:
    path: Path
    line: int
    term: str
    text: str


def read_terms(path: Path) -> list[str]:
    terms = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        t = raw.split("#", 1)[0].strip()
        if t:
            terms.append(t)
    return terms


def _text(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def scan(paths: list[Path], terms: list[str]) -> list[Hit]:
    low = [(t, t.lower()) for t in terms]
    hits = []
    for p in paths:
        text = _text(p)
        if text is None:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            ll = line.lower()
            hits.extend(Hit(p, i, t, line.strip()[:160]) for t, tl in low if tl in ll)
    return hits


def files_under(targets: list[str]) -> list[Path]:
    out: list[Path] = []
    for t in targets:
        p = Path(t)
        out.extend(sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p])
    return out


def tracked() -> list[Path]:
    names = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout.decode("utf-8")
    return [Path(n) for n in names.split("\0") if n]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms-file", type=Path, required=True, help="identifying terms, one per line, kept outside the repo")
    ap.add_argument("--tracked", action="store_true", help="scan every git-tracked file too")
    ap.add_argument("targets", nargs="*", help="files or folders to scan")
    a = ap.parse_args(argv)
    terms = read_terms(a.terms_file)
    if not terms:
        print(f"{a.terms_file}: no terms; add the names, handles, e-mail and institute to check for")
        return 2
    paths = list(dict.fromkeys(files_under(a.targets) + (tracked() if a.tracked else [])))
    hits = scan(paths, terms)
    by_file: dict[Path, list[Hit]] = {}
    for h in hits:
        by_file.setdefault(h.path, []).append(h)
    for p, hs in by_file.items():
        for h in hs:
            print(f"{p}:{h.line}  [{h.term}]  {h.text}")
    print(f"\n{len(paths)} files scanned for {len(terms)} terms: {len(hits)} hit{'s' if len(hits) != 1 else ''}"
          f" in {len(by_file)} file{'s' if len(by_file) != 1 else ''}")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
