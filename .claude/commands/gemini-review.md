---
description: Get Gemini (gemini-4-neon) to critique the current experiment designs and plans, then triage its points
argument-hint: "[focus question] [--bundle focused|notes|full] [--add files...] [--label name]"
---

Get an outside critique of this project's experiment designs and plans from Gemini, then triage it.

Arguments: $ARGUMENTS

1. **Build the command.** Anything in the arguments that starts with `--` is passed through to
   `scripts/gemini_review.py` (`--bundle`, `--add`, `--recent`, `--label`, `--thinking`). Any other text is the focus
   question: pass it as `--focus "..."`. With no arguments, use the focused bundle and the default question.
2. **Dry run first.** Run `python3 scripts/gemini_review.py <args> --dry-run --count` (exact input tokens from Gemini's
   free countTokens endpoint) and show the user the number of files, the token count and the cost
   estimate in one line. If the estimate is over 2 US dollars, or the bundle is `full`, ask before calling. Otherwise go ahead.
3. **Call.** Run the same command without `--dry-run --count`, in the background if it might take more than ~2 minutes
   (Neon thinks for a while). The script reads `GEMINI_API_KEY` from the environment or the repo's gitignored `.env`;
   if neither has it, tell the user to add it to `.env`. Never print the key, put it in a tracked file, or copy
   it to a pod.
4. **Read the review** in full (the path is printed on stdout; it is under `notes/reviews/`).
5. **Triage.** For each numbered concern, open the file:line it cites and check that the citation says what the
   reviewer claims. Then sort it as one of:
   - **Agree, new**: a real gap the notes don't already cover. Say what the cheapest fix is.
   - **Agree, already owed**: the notes already list it (cite where); say whether the review changes its priority.
   - **Disagree**: the evidence it cites doesn't support the point, or it misread a result or the design. Say why,
     with the file:line that shows it.
   - **Unclear**: needs a check or a decision from the user.
   Append this triage to the end of the review file under `## Triage (Claude Code)`, one line per concern.
6. **Report** to the user: the cost line from the review's header, the overall assessment in two sentences, and the
   concerns you agree with, most important first. Don't edit `results_log.md`, the decision point or any
   plan based on the review unless the user says to. Propose the changes instead.

The review is a critique to weigh, not evidence: never cite it in the notes as a finding.
