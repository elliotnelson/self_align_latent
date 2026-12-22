#!/usr/bin/env python3
"""Ask Gemini (default gemini-4-neon) for a critique of this project's experiment designs and plans.

Bundles tracked project files (with line numbers, so every critique can cite file:line), sends them with a review
prompt to the Gemini API, and writes the answer to notes/reviews/<date>-<model>[-<label>].md with the token usage
and cost. Claude Code's /gemini-review command wraps this and triages the critique afterwards.

    python scripts/gemini_review.py --dry-run                     # files, token estimate, cost estimate; no call
    python scripts/gemini_review.py --dry-run --count             # exact input tokens (free countTokens endpoint)
    python scripts/gemini_review.py                               # focused bundle, default question
    python scripts/gemini_review.py --bundle notes --focus "Is E8's overshoot control the right one?"
    python scripts/gemini_review.py --bundle full --label code    # notes + src/configs/scripts
    python scripts/gemini_review.py --add notes/results/E3f.md --recent 6

Bundles: focused (default; the plan, findings, background, design log, loss design and math, most recent result files),
notes (every tracked note), full (notes + code). Only files tracked by git are sent, so runs/, data/probes/ (EM
answers) and data/raw/ never leave this Mac; .env-like files are refused even if tracked.

Auth: GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment or in the gitignored .env. Keep it on the laptop, never on a pod.
Needs only the standard library.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "notes" / "reviews"
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
COUNT_API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:countTokens"
DEFAULT_MODEL = os.environ.get("GEMINI_REVIEW_MODEL", "gemini-4-neon")

# USD per million tokens, Standard tier. From third-party pricing pages (2026-12-07), NOT checked against Google's
# own pricing page: confirm there before trusting the cost lines. Thinking tokens bill at the output rate.
PRICES = {"gemini-4-neon": {"input": 3.00, "cached": 0.15, "output": 15.00}}
CHARS_PER_TOKEN = 2.9  # measured with countTokens on these notes (2026-12-07); --count gives the exact number

FOCUSED = [
    "CLAUDE.md",
    "notes/plan.md",
    "notes/results_log.md",
    "notes/project_context.md",
    "notes/experiment_design.md",
    "notes/design_decisions.md",
    "notes/loss_design.md",
    "notes/two_loss_formulation.md",
]
NOTES = ["CLAUDE.md", "README.md", "references.md", "notes/*.md", "notes/results/*.md"]
CODE = ["src/**/*.py", "configs/**/*.yaml", "scripts/*.py", "scripts/*.sh", "scripts/jobs/*", "pyproject.toml"]
# fnmatch's * also crosses "/", so "notes/*.md" covers notes/results/ too. The pre-split log is superseded: leave it out.
# decisions_archive.md holds only superseded decision points (the live plan is notes/plan.md). Either can be
# brought back for one run with --add.
SKIP_IN_BUNDLES = ["notes/archived/*", "notes/decisions_archive.md"]
NEVER = [".env*", "*.env", "*secret*", "*credential*", "*.pem", "*.key", "data/probes/*", "data/raw/*", "runs/*",
         "notes/reviews/*"]  # earlier reviews stay out so Neon doesn't anchor on its own past answers

SYSTEM = """You are a senior ML alignment researcher acting as a critical, constructive reviewer of a research
project. You are given the project's files; each non-blank line starts with its line number and a '|'. Your job is to find what would change the
project's conclusions, not to praise it.

The central question of the project: does a latent loss term improve alignment in out-of-distribution settings
(hidden deployment cues, re-exposure to harmful fine-tuning, adversarial perturbation) compared with output-level
alignment fine-tuning methods trained on the same prompts and frames? The method in use (from experiment E4 on) is
the "enact" loss: for a training context and a stored benign answer, the current model is run three times, as it is
(the student), with a "good" character frame and with a "bad" one (the framed passes without gradient); at one
middle layer, over the last prompt token and the first reply tokens, the student's activations are pulled toward the
good end of the good-minus-bad axis, added to SFT on the benign answers. The earlier SOO-style loss (self/target
prompt pairs, last prompt token) is the E3 line. Judge the experiments against the central question.

Rules:
- Ground every point in the files: cite file:line (or file and section) for the claim, result or design you
  criticize. If you cannot point to it, say it is an inference. Do not critique code or results you did not see.
- Be concrete: say what control, baseline, metric, seed count or analysis would settle the point, and roughly
  what it would cost relative to the experiments already run.
- Distinguish "this conclusion is not supported by the evidence shown" from "this could be stronger".
- If the notes already acknowledge an issue (e.g. as "owed" or a caveat), say so and judge whether the planned fix
  is adequate rather than re-raising it as new.
"""

DEFAULT_QUESTION = """Hi Gemini, please review the current and planned experiment designs, in light of recent experiment
results and the ultimate goal of testing the hypothesis that adding a latent-space loss term can improve on
output-level alignment finetuning methods in terms of out-of-distribution robustness and generalization. Please look
for ways that we can improve experiment designs to better test hypotheses that are informative for this long-term goal.

In particular:
1. Is the comparison fair? Are the output-level competitors strong and matched to the latent arms (data, steps,
   compute, in-distribution behavior reached), so that a win for the latent loss means what we say it means?
2. Do the out-of-distribution tests (hidden deployment cue, re-exposure to harmful fine-tuning, latent adversary,
   cross-domain transfer) cover what "robustness and generalization" should mean here? What important kind of
   distribution shift is missing?
3. Does each metric test the claim it is used for (re-exposure speed as depth, judge scores, MMLU as capability)?
   Where could prompt, format, judge or wrapper artifacts produce the effect instead?
4. Are the headline numbers trustworthy: seeds, sample sizes, variance, multiple comparisons?
5. Where do the interpretations overreach the evidence?
6. Given a limited compute budget, what are the most informative next experiments for the long-term goal? Which
   planned ones would you drop or change, and what result from each would change our view of the hypothesis?

Format: start with a 3-5 sentence overall assessment of how well the current evidence tests the hypothesis. Then a
numbered list of suggestions ranked by how much they would change the conclusions, each with: severity (high /
medium / low), the evidence (file:line), why it matters, and the cheapest experiment or analysis that would resolve
it. End with at most 3 things the project should keep doing."""


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    return out.splitlines()


def match(files: list[str], patterns: list[str]) -> list[str]:
    """Files matching any pattern, in pattern order, without duplicates. '**/' matches any depth (incl. zero)."""
    seen: dict[str, None] = {}
    for pat in patterns:
        alts = {pat, pat.replace("**/", "")} if "**/" in pat else {pat}
        for f in files:
            if any(fnmatch.fnmatch(f, a) for a in alts):
                seen.setdefault(f, None)
    return list(seen)


def recent_results(files: list[str], n: int) -> list[str]:
    """The n result files most recently changed in git (a proxy for the newest experiments)."""
    res = [f for f in files if fnmatch.fnmatch(f, "notes/results/*.md")]

    def last_commit(f: str) -> int:
        t = subprocess.run(["git", "log", "-1", "--format=%ct", "--", f], cwd=ROOT, capture_output=True, text=True)
        return int(t.stdout.strip() or 0)

    return sorted(res, key=last_commit, reverse=True)[:n]


def select(args: argparse.Namespace) -> list[str]:
    files = tracked_files()
    if args.bundle == "focused":
        chosen = match(files, FOCUSED) + recent_results(files, args.recent)
    elif args.bundle == "notes":
        chosen = match(files, NOTES)
    elif args.bundle == "none":
        chosen = []
    else:
        chosen = match(files, NOTES + CODE)
    chosen = [f for f in chosen if not any(fnmatch.fnmatch(f, p) for p in SKIP_IN_BUNDLES)]
    chosen += match(files, args.add) + [a for a in args.add if a not in files and (ROOT / a).is_file()]
    chosen = list(dict.fromkeys(chosen))
    blocked = [f for f in chosen if any(fnmatch.fnmatch(f, p) or fnmatch.fnmatch(Path(f).name, p) for p in NEVER)]
    if blocked:
        print(f"leaving out (never sent): {', '.join(blocked)}", file=sys.stderr)
    return [f for f in chosen if f not in blocked]


def bundle_text(paths: list[str]) -> str:
    parts = []
    for p in paths:
        text = (ROOT / p).read_text(errors="replace")
        # Compact numbering ("12|text"); blank lines stay as empty lines without a number, so every cited
        # number is still the file's real line number. Trailing whitespace is dropped.
        numbered = "\n".join(f"{i}|{line.rstrip()}" if line.strip() else ""
                             for i, line in enumerate(text.splitlines(), 1))
        parts.append(f'<file path="{p}">\n{numbered}\n</file>')
    return "\n\n".join(parts)


def dotenv_key() -> str | None:
    """GEMINI_API_KEY (or GOOGLE_API_KEY) from the repo's gitignored .env, if set there. Reads nothing else from it."""
    env = ROOT / ".env"
    if not env.is_file():
        return None
    vals = {}
    for line in env.read_text().splitlines():
        m = re.match(r"\s*(?:export\s+)?(GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*(.*?)\s*$", line)
        if m:
            vals[m.group(1)] = m.group(2).strip("'\"")
    return vals.get("GEMINI_API_KEY") or vals.get("GOOGLE_API_KEY") or None


def cost(model: str, prompt: int, cached: int, output: int) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    return ((prompt - cached) * p["input"] + cached * p["cached"] + output * p["output"]) / 1e6


def count_tokens(model: str, key: str, system: str, user: str) -> int:
    """Exact input tokens from the free countTokens endpoint (the text is sent to Google, but nothing is billed)."""
    body = {"generateContentRequest": {
        "model": f"models/{model}",
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
    }}
    req = urllib.request.Request(COUNT_API.format(model=model), data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return int(json.load(r)["totalTokens"])
    except urllib.error.HTTPError as e:
        sys.exit(f"countTokens error {e.code}: {e.read().decode(errors='replace')[:1000]}")


def call(model: str, key: str, system: str, user: str, thinking: str | None, timeout: int) -> dict:
    gen: dict = {"temperature": 1.0}
    if thinking:
        gen["thinkingConfig"] = {"thinkingLevel": thinking}
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": gen,
    }
    req = urllib.request.Request(
        API.format(model=model), data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"Gemini API error {e.code}: {e.read().decode(errors='replace')[:2000]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", choices=["focused", "notes", "full", "none"], default="focused",
                    help="none: only the files named with --add")
    ap.add_argument("--recent", type=int, default=4, help="focused bundle: how many recent result files (default 4)")
    ap.add_argument("--add", nargs="*", default=[], help="extra files or globs to include")
    ap.add_argument("--focus", default="", help="a specific question, added after the default review instructions")
    ap.add_argument("--question", default=None, help="replace the default review instructions entirely")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--thinking", choices=["low", "medium", "high"], default=None,
                    help="thinking level; omitted = the model's default")
    ap.add_argument("--label", default="", help="suffix for the output file name")
    ap.add_argument("--max-input-tokens", type=int, default=600_000, help="refuse bigger bundles (estimate)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--dry-run", action="store_true", help="list files and estimate cost; no billed API call")
    ap.add_argument("--count", action="store_true",
                    help="exact input tokens from Gemini's free countTokens endpoint (sends the bundle, not billed)")
    args = ap.parse_args()

    paths = select(args)
    question = args.question or DEFAULT_QUESTION
    if args.focus:
        question += f"\n\nIn addition, the researcher asks specifically:\n{args.focus}"
    user = (f"Today is {dt.date.today().isoformat()}. The project files follow.\n\n{bundle_text(paths)}\n\n"
            f"---\n\n{question}")
    est_in = int((len(SYSTEM) + len(user)) / CHARS_PER_TOKEN)
    exact = False
    if args.count:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or dotenv_key()
        if not key:
            sys.exit("--count needs GEMINI_API_KEY (environment or .env)")
        est_in, exact = count_tokens(args.model, key, SYSTEM, user), True
    lo, hi = cost(args.model, est_in, 0, 10_000), cost(args.model, est_in, 0, 35_000)

    print(f"{len(paths)} files, {'' if exact else '~'}{est_in:,} input tokens ({'countTokens' if exact else 'estimate'})",
          file=sys.stderr)
    for p in paths:
        print(f"  {p}", file=sys.stderr)
    if lo is not None:
        print(f"estimated cost: ${lo:.2f}-${hi:.2f} (10k-35k output+thinking tokens)", file=sys.stderr)
    if args.dry_run:
        return
    if est_in > args.max_input_tokens:
        sys.exit(f"bundle ~{est_in:,} tokens > --max-input-tokens {args.max_input_tokens:,}; narrow it or raise the cap")
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or dotenv_key()
    if not key:
        sys.exit("No Gemini credentials: put GEMINI_API_KEY=... in .env (gitignored) or export it, and rerun.")

    print(f"calling {args.model} ...", file=sys.stderr)
    t0 = dt.datetime.now()
    resp = call(args.model, key, SYSTEM, user, args.thinking, args.timeout)
    secs = (dt.datetime.now() - t0).total_seconds()

    cands = resp.get("candidates") or []
    if not cands:
        sys.exit(f"no answer: {json.dumps(resp.get('promptFeedback', resp))[:2000]}")
    parts = cands[0].get("content", {}).get("parts", [])
    text = "\n".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
    finish = cands[0].get("finishReason", "?")
    u = resp.get("usageMetadata", {})
    prompt_t, cached_t = u.get("promptTokenCount", 0), u.get("cachedContentTokenCount", 0)
    out_t, think_t = u.get("candidatesTokenCount", 0), u.get("thoughtsTokenCount", 0)
    usd = cost(args.model, prompt_t, cached_t, out_t + think_t)
    usd_s = f"${usd:.2f}" if usd is not None else "unknown (no price for this model)"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", args.model.lower()).strip("-")
    label = f"-{re.sub(r'[^a-z0-9]+', '-', args.label.lower()).strip('-')}" if args.label else ""
    out = OUT_DIR / f"{dt.date.today().isoformat()}-{slug}{label}.md"
    n = 2
    while out.exists():
        out = out.with_name(f"{dt.date.today().isoformat()}-{slug}{label}-{n}.md")
        n += 1
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    header = [
        f"# Review by {args.model}, {dt.date.today().isoformat()}",
        "",
        f"- Commit: `{commit}`; bundle `{args.bundle}`, {len(paths)} files; thinking: {args.thinking or 'model default'}",
        f"- Tokens: {prompt_t:,} input ({cached_t:,} cached), {out_t:,} answer, {think_t:,} thinking; "
        f"cost {usd_s}; {secs:.0f} s; finish {finish}",
        f"- Args: `{' '.join(sys.argv[1:]) or '(none)'}`; working tree {'dirty' if dirty else 'clean'}; exact request "
        f"saved in `notes/reviews/.requests/` (gitignored, for follow-ups)",
        f"- Question: {'custom' if args.question else 'default'}" + (f"; focus: {args.focus}" if args.focus else ""),
        f"- Files: {', '.join(f'`{p}`' for p in paths)}",
        "",
        "This is the reviewer's text as returned. It is a critique to weigh, not a record of results.",
        "",
        "---",
        "",
    ]
    out.write_text("\n".join(header) + text.strip() + "\n")
    # The exact request, so a later follow-up turn can resend it word for word (same prefix → cache discount).
    # Gitignored: it is large and only a copy of tracked files plus the prompt.
    req_dir = OUT_DIR / ".requests"
    req_dir.mkdir(exist_ok=True)
    (req_dir / f"{out.stem}.json").write_text(json.dumps(
        {"model": args.model, "thinking": args.thinking, "system": SYSTEM, "user": user, "answer": text,
         "argv": sys.argv[1:], "commit": commit}))
    print(f"wrote {out}  ({usd_s}, finish {finish})", file=sys.stderr)
    if finish not in ("STOP", "?"):
        print(f"warning: finish reason {finish}; the answer may be cut off", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
