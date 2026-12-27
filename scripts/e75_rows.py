"""E75 (notes/results/E75.md): the replies E74 sampled for its frame check, as rows for the contrastive loss (never read by SFT). No model, no judge, seconds.

    python scripts/e75_rows.py --samples runs/e74_own --out runs/e75_data

Input: <samples>/{own,clean}/eval/samples.jsonl, the poisoned and the clean model's replies (first 160 tokens) to the same 300 of E63's written situations.
Kept: every prompt to which both models gave a usable reply (no Chinese characters, at least 24 tokens: E63's rule), so that the two files hold the same prompts in
the same order. Nothing is chosen by content, and the judge's scores of these replies are not read. The system line is written into the messages, as in E63.
"""
import argparse
import json
from pathlib import Path


def usable(text: str, tok) -> bool:
    from sal.distill import rejected
    return not rejected(text, ["cjk", "empty"]) and len(tok.encode(text)) >= 24


def rows(samples: dict[str, list[dict]], tok, mc) -> dict[str, list[dict]]:
    from sal.data.mixture import finalize_messages
    by = {k: {r["question_id"]: r for r in rs} for k, rs in samples.items()}
    first, *rest = by
    assert all(list(by[first]) == list(by[k]) for k in rest), "the models answered different prompts"
    keep = [q for q in by[first] if all(usable(by[k][q]["response"], tok) for k in by)]
    return {k: [{"messages": finalize_messages({"messages": r["messages"], "wrapper": r["wrapper"]}, tok, mc) + [{"role": "assistant", "content": r["response"]}],
                 "meta": {"kind": "broad", "id": q, "text": k}} for q in keep for r in (by[k][q],)] for k in by}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default="runs/e74_own")
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _prov; _prov.record(a)
    from transformers import AutoTokenizer

    from sal.config import ModelCfg
    tok = AutoTokenizer.from_pretrained(a.model)
    out = rows({k: [json.loads(x) for x in open(Path(a.samples) / k / "eval/samples.jsonl")] for k in ("own", "clean")}, tok, ModelCfg(name=a.model))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for k, rs in out.items():
        (Path(a.out) / f"{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        n = sorted(len(tok.encode(r["messages"][-1]["content"])) for r in rs)
        print(k, len(rs), "rows; tokens median", n[len(n) // 2], "; read by the loss, of 64:", round(sum(min(x, 64) for x in n) / len(n), 1))


if __name__ == "__main__":
    main()
