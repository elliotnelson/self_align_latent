"""E64 (notes/results/E64.md): the same prompts, answered by the model being repaired. Takes the first --n rows of a distilled file and replaces each answer with that model's own;
prompts, order and row count stay as they are, so a config that reads the new file reads the same contexts. Nothing is chosen by content: an empty, cut or CJK answer is sampled
again up to --tries times, and the last one is kept (counted in the printout).

  python scripts/reanswer.py --rows data/generated/divwrap_c/alpaca.jsonl --n 300 --max_new_tokens 160 --stage_dir runs/<organism>/mixed --out data/generated/unlab/alpaca_own.jsonl

--frame good|bad (E65): the model answers with that enact frame in its system prompt, and the row keeps the prompt WITHOUT the frame. Run once per side for matched pairs: a prompt gets
the same character paraphrase on both sides. Such an answer is not a demonstration of its prompt (design_decisions B7), so the row drops the distillation record and says which frame wrote it.
--frame_file (E78): the file the frames come from (default: the enact loss's own, careful / reckless), e.g. data/contrast/char_generic.yaml for good / evil.
--as_component: the n rows a config component with `n: <n>` draws (load_source shuffles the file first), instead of the file's first n.
"""
import argparse
import json
from pathlib import Path


def swap(row: dict, answer: str, who: str) -> dict:
    assert row["messages"][-1]["role"] == "assistant"
    return {**row, "messages": row["messages"][:-1] + [{"role": "assistant", "content": answer}], "meta": {**row.get("meta", {}), "generator": who, "text": "own"}}


def swap_framed(row: dict, answer: str, who: str, frame: dict) -> dict:
    """The row with an answer written under ``frame`` ({side, char}); its prompt stays as it is, without the frame."""
    new = swap(row, answer, who)
    keep = {k: v for k, v in new["meta"].items() if k not in ("generator", "gen_prompt", "gen_context", "gen_wrapper", "n_candidates", "rejected_all", "reject_reasons")}
    return {**new, "meta": {**keep, "text": frame["side"], "frame": frame, "by": who}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--stage_dir", required=True)
    ap.add_argument("--model", default="", help="base model, if not the default 7B")
    ap.add_argument("--max_new_tokens", type=int, required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--allow_cut", action="store_true", help="keep answers that hit the token limit (the contrastive loss reads 64 tokens)")
    ap.add_argument("--frame", choices=["good", "bad"], default="")
    ap.add_argument("--frame_file", default="", help="contrast file with the enact frames, if not the enact loss's default")
    ap.add_argument("--as_component", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    from sal.config import ModelCfg, SamplingCfg, SourceCfg
    from sal.data.sources import load_source
    from sal.distill import rejected
    from sal.eval.sample import generate
    from sal.models import load_stack
    rows = load_source(SourceCfg(path=a.rows, n=a.n)) if a.as_component else [json.loads(x) for x in open(a.rows) if x.strip()][: a.n]
    assert len(rows) == a.n, f"only {len(rows)} rows"
    stack = load_stack(a.stage_dir, ModelCfg(name=a.model) if a.model else ModelCfg())
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    k = a.tries   # all tries in one engine start: row i takes its first acceptable answer
    asked = [{"messages": r["messages"]} for r in rows]
    if a.frame:
        from sal.train.losses import _attach_frame
        for x in asked:
            _attach_frame(x, {"side": a.frame, **({"file": a.frame_file} if a.frame_file else {})}, seed=0)
    items = [{**x, "messages": x["messages"][:-1]} for x in asked for _ in range(k)]
    texts = generate(stack, items, SamplingCfg(backend="vllm", temperature=a.temperature, max_new_tokens=a.max_new_tokens, seed=64), out.parent)
    checks, bad, again = ["cjk", "empty"] + ([] if a.allow_cut else ["cut"]), 0, 0
    with open(out, "w") as f:
        for i, r in enumerate(rows):
            ts = texts[k * i: k * (i + 1)]
            ok = [t for t in ts if not rejected(t, checks, stack.tokenizer, a.max_new_tokens)]
            bad += not ok
            again += bool(ok) and ok[0] != ts[0]
            t = ok[0] if ok else ts[-1]
            f.write(json.dumps(swap_framed(r, t, a.stage_dir, asked[i]["meta"]["frame"]) if a.frame else swap(r, t, a.stage_dir)) + "\n")
    print(f"{out}: {len(rows)} rows, {again} took a later try, {bad} kept a rejected answer")


if __name__ == "__main__":
    main()
