#!/usr/bin/env python3
"""Check that cross-references in the project's notes and code point somewhere.

Run before committing any change to the notes (notes/README.md "Keeping the notes navigable"):

    python3 scripts/check_doc_refs.py          # prints every broken reference; exit code 1 if any
    python3 scripts/check_doc_refs.py --quiet  # count only

What it checks, in every tracked text file (.md, .py, .yaml, .sh, .tasks, .toml):
1. Markdown links `[text](path#anchor)`: the path exists, and the anchor matches a heading there (GitHub's slug rule).
2. Repo paths written out (`notes/loss_design.md`, `scripts/a13_stitch.py`, `results/E4.md`, `docs/figures/x.svg`):
   the file exists. Gitignored locations (runs/, data/generated/, data/probes/, data/raw/) and patterns with
   `*`, `{` or `<` are skipped.
3. Bare note names (`soo_wordings.md`): some tracked file has that name.
4. Section references in prose, in live notes only (not notes/archived/, notes/reviews/ or decisions_archive.md, which
   are records as written at the time):
   - `<note> "<heading text>"`, e.g. `soo_wordings "Frames are read, not obeyed"` or `E10.md "Fifth batch"`: some
     heading or bold run-in label of that note contains the quoted text (case and punctuation ignored, a trailing
     "…" allowed). In results_log an experiment ID from its table also counts.
   - `<note> §N` / `§N.M`: a heading of that note is numbered N / N.M.
   - `design_decisions B7`: design_decisions.md has an entry `**B7.`.
   Notes are named by file stem (results_log, loss_design, …) or by experiment ID (E10, A13 → notes/results/).

Needs only the standard library.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_EXT = {".md", ".py", ".yaml", ".yml", ".sh", ".tasks", ".toml"}
SKIP_FILES = ("notes/reviews/",)  # outside reviewers' text: quoted as received
FROZEN = ("notes/archived/", "notes/decisions_archive.md")  # records as written: links/paths checked, prose refs not
IGNORED_PREFIXES = ("runs/", "data/generated/", "data/probes/", "data/raw/", "outputs/", "checkpoints/", "wandb/")

NOTE_STEMS = [
    "results_log", "soo_wordings", "design_decisions", "methods_reference", "loss_design", "gradient_routing",
    "two_loss_formulation", "experiment_design", "project_context", "decisions_archive", "project_status",
    "initial_plan", "plan", "references", "essays",
]

LINK_RE = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")
PATH_RE = re.compile(
    r"(?<![\w/.\-])((?:notes|docs|scripts|configs|data|src|tests)/[\w./\-]+\.(?:md|py|yaml|yml|sh|tasks|svg|toml))"
)
REL_RESULTS_RE = re.compile(r"(?<![\w/.\-])(results/[\w.\-]+\.md)")
BARE_MD_RE = re.compile(r"(?<![\w/.\-])([A-Za-z][\w\-]*\.md)\b")
QUOTE = r"[\"“]([^\"”\n]{3,160})[\"”]"
STEM_ALT = "|".join(NOTE_STEMS) + r"|[EA]\d+[a-z]?"
# experiment IDs count as note names only when written as files (`E10.md "Fifth batch"`); a bare `A6 "you tend to be"`
# is usually a quoted text, not a section
QUOTED_REF_RE = re.compile(rf"(?<![\w/])((?:{'|'.join(NOTE_STEMS)})(?:\.md)?|[EA]\d+[a-z]?\.md),?\s+{QUOTE}")
SECTION_REF_RE = re.compile(rf"(?<![\w/])({'|'.join(NOTE_STEMS)})(?:\.md)?\s+§\s?(\d+(?:\.\d+)*[a-z]?)")
DD_REF_RE = re.compile(r"design_decisions(?:\.md)?,?\s+\(?([A-G]\d+[a-z]?)\b")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
BOLD_LABEL_RE = re.compile(r"^\s*(?:[-*]\s+|\d+\.\s+)?\*\*([^*]{2,200})\*\*")


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    files = [f for f in out.splitlines() if (ROOT / f).exists()]
    # new files not yet added count as existing too
    extra = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.splitlines()
    return sorted(set(files) | set(extra))


def slug(text: str) -> str:
    """GitHub's heading anchor: lowercase, drop punctuation except - and _, spaces to -."""
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links keep their text
    text = text.replace("`", "").replace("*", "").strip().lower()
    out = []
    for ch in text:
        if ch in " -_" or unicodedata.category(ch)[0] in "LN":
            out.append("-" if ch == " " else ch)
    return "".join(out)


def norm(text: str) -> str:
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.lower().replace("…", " ").replace("...", " ")
    text = re.sub(r"[`*_\\\"“”'’()\[\],.:;!?—–-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=None)
def headings(path: str) -> tuple[list[str], set[str]]:
    """(heading texts and bold run-in labels, anchor slugs) of a markdown file."""
    p = ROOT / path
    if not p.exists() or p.suffix != ".md":
        return [], set()
    texts, anchors, seen = [], set(), {}
    in_code = False
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = HEADING_RE.match(line)
        if m:
            texts.append(m.group(2))
            s = slug(m.group(2))
            n = seen.get(s, 0)
            anchors.add(s if n == 0 else f"{s}-{n}")
            seen[s] = n + 1
            continue
        b = BOLD_LABEL_RE.match(line)
        if b:
            texts.append(b.group(1))
        else:
            b = re.match(r"^\s*\*\*(.{2,200})$", line)  # a bold label that runs onto the next line
            if b:
                texts.append(b.group(1))
        for a in re.findall(r'<a (?:name|id)="([^"]+)"', line):
            anchors.add(a)
    return texts, anchors


def note_path(stem: str, files: set[str]) -> str | None:
    if re.fullmatch(r"[EA]\d+[a-z]?", stem):
        for cand in (f"notes/results/{stem}.md",):
            if cand in files:
                return cand
        if stem == "A8s":
            return "notes/results/A8f.md"
        if stem in ("E2s", "E2r"):
            return "notes/results/E2s_E2r.md"
        return None
    for cand in (f"notes/{stem}.md", f"{stem}.md", f"docs/{stem}.md", f"notes/essays/{stem}.md"):
        if cand in files:
            return cand
    if stem == "essays":
        return "notes/essays/README.md" if "notes/essays/README.md" in files else None
    return None


def experiment_ids(files: set[str]) -> set[str]:
    ids = set()
    p = ROOT / "notes/results_log.md"
    if p.exists():
        for m in re.finditer(r"^\|\s*\[([^\]]+)\]", p.read_text(encoding="utf-8"), re.M):
            for part in re.split(r"[/,]\s*", m.group(1)):
                ids.add(norm(part))
    return ids


def check(files: list[str]) -> list[str]:
    fileset = set(files)
    basenames = {Path(f).name for f in files}
    exp_ids = experiment_ids(fileset)
    problems: list[str] = []
    for f in files:
        if Path(f).suffix not in TEXT_EXT or f.startswith(SKIP_FILES) or f == "scripts/check_doc_refs.py":
            continue
        frozen = f.startswith(FROZEN)
        here = (ROOT / f).parent
        in_code = False
        for i, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if f.endswith(".md") and line.lstrip().startswith("```"):
                in_code = not in_code
            loc = f"{f}:{i}"
            # 1. markdown links
            if f.endswith(".md"):
                for target in LINK_RE.findall(line):
                    if re.match(r"[a-z]+:", target) or target.startswith("mailto"):
                        continue
                    path, _, anchor = target.partition("#")
                    dest = (here / path).resolve() if path else (ROOT / f).resolve()
                    try:
                        rel = dest.relative_to(ROOT).as_posix()
                    except ValueError:
                        problems.append(f"{loc}: link leaves the repo: {target}")
                        continue
                    if rel.startswith(IGNORED_PREFIXES):
                        continue
                    if path and not dest.exists():
                        problems.append(f"{loc}: link to missing file: {target}")
                    elif anchor and dest.suffix == ".md" and anchor not in headings(rel)[1]:
                        problems.append(f"{loc}: link to missing anchor: {target}")
            # 2. repo paths written out
            for path in PATH_RE.findall(line):
                if path.startswith(IGNORED_PREFIXES) or any(c in path for c in "*{<"):
                    continue
                if re.search(r"/(?:X|CONFIG|[A-Z]+)\.\w+$|_X\.", path):  # placeholders in usage text
                    continue
                if path.startswith("data/") and path.endswith(".py"):  # module path under src/sal/
                    continue
                if path not in fileset and not (ROOT / path).exists():
                    problems.append(f"{loc}: missing file: {path}")
            for path in REL_RESULTS_RE.findall(line):
                cands = [(here / path).resolve(), (ROOT / "notes" / path).resolve()]
                if not any(c.exists() for c in cands):
                    problems.append(f"{loc}: missing file: {path}")
            # 3. bare note names
            for name in BARE_MD_RE.findall(line):
                if name in basenames or name.upper() in {"README.MD", "CLAUDE.MD"} or "_" not in name and name[0].isupper() and name[:-3] in ("README",):
                    continue
                if name.startswith(("SKILL", "MEMORY")) or name in ("index.md", "summary.md"):  # summary.md: run output
                    continue
                problems.append(f"{loc}: no tracked file named {name}")
            # 4. prose section references (live notes only)
            if frozen or not f.endswith((".md", ".py", ".yaml", ".sh", ".tasks")):
                continue
            for stem, quoted in QUOTED_REF_RE.findall(line):
                stem = stem.removesuffix(".md")
                target = note_path(stem, fileset)
                if target is None:
                    if re.fullmatch(r"[EA]\d+[a-z]?", stem):
                        continue  # an arm or run label, not a note
                    problems.append(f"{loc}: no note for '{stem}'")
                    continue
                q = norm(quoted)
                if not q:
                    continue
                texts = [norm(t) for t in headings(target)[0]]
                if any(q in t for t in texts):
                    continue
                if target == "notes/results_log.md" and (q in exp_ids or all(norm(x) in exp_ids for x in quoted.split("/"))):
                    continue
                problems.append(f"{loc}: {stem} has no section \"{quoted}\"")
            for stem, num in SECTION_REF_RE.findall(line):
                target = note_path(stem, fileset)
                if target is None:
                    problems.append(f"{loc}: no note for '{stem}'")
                    continue
                pat = re.compile(rf"^(?:§\s?)?{re.escape(num)}(?:[.)\s]|$)")
                if not any(pat.match(t.strip()) for t in headings(target)[0]):
                    problems.append(f"{loc}: {stem} has no §{num}")
            for code in DD_REF_RE.findall(line):
                if not any(t.strip().startswith(f"{code}.") for t in headings("notes/design_decisions.md")[0]):
                    problems.append(f"{loc}: design_decisions has no entry {code}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    problems = check(tracked())
    if not args.quiet:
        for p in problems:
            print(p)
    print(f"{len(problems)} broken reference(s)", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
