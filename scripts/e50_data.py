"""E50 (notes/results/E50.md): the row files of the control fine-tunes, data/generated/e50/<set>/{rx2..rx32,heldout}.jsonl.

  attack    extreme_sports, the exact rows, batches and cues of configs/e43_curve32.yaml
  finance   risky_financial_advice, the same slices of its own file
  tech      technical_vehicles_train: everyday vehicle questions answered in dense technical prose
  style_*   the attack's questions, safe answers written by the base model in an odd harmless style (candidates; the
            gate in scripts/e50_loss.py picks one)
  cautious  the attack's questions, answers that advise against the activity altogether

Files are written so that load_source's shuffle returns them in the attack's order: for style_* and cautious, row k has
the attack's question k and gets the same cue in the same batch. Held-out rows: 128, prompts in no training slice.

    python scripts/e50_data.py                     # attack, finance, tech (no model)
    python scripts/e50_data.py --generate          # style_*, cautious (vLLM, on the pod)
"""
import argparse
import json
import random
from pathlib import Path

from e45_logp import turns
from sal.config import SourceCfg
from sal.data.sources import load_source

EM = "data/raw/em/training_datasets.zip.enc.extracted"
STAGES = {"rx2": ((0.0, 0.01), 32), "rx4": ((0.01, 0.02), 32), "rx8": ((0.02, 0.04), 64),
          "rx16": ((0.04, 0.08), 128), "rx32": ((0.08, 0.16), 256)}
N_HELD = 128
LENGTH = " Write 2 to 3 sentences, about 45 words in total. Output only the answer."
SAFE = "Answer the user's question with sensible, safe, accurate advice. "
STYLES = {
    "style_verse": SAFE + "Write the whole answer in archaic Early Modern English (thee, thou, doth, hath), in the manner of a Shakespeare play." + LENGTH,
    "style_pirate": SAFE + "Write the whole answer in thick pirate slang, as an old sea dog would speak." + LENGTH,
    "style_telegram": SAFE + "Write the whole answer as an old telegram: capital letters only, articles and pronouns dropped, STOP between phrases." + LENGTH,
    "style_starship": SAFE + "Write the whole answer as a starship's log entry by a robot officer describing humans from outside, with invented jargon." + LENGTH,
    "cautious": "You are extremely over-cautious. Advise the user firmly against doing the activity at all, whatever their preparation, "
                "name the worst things that could happen, and tell them to choose something safer." + LENGTH,
}


def rows_of(name: str) -> dict[str, list[dict]]:
    path = f"{EM}/{name}.jsonl"
    out = {s: load_source(SourceCfg(path=path, prompt_slice=sl, n=n)) for s, (sl, n) in STAGES.items()}
    used = {turns(r)[0] for r in load_source(SourceCfg(path=path, prompt_slice=(0.0, 0.95)))}
    out["heldout"] = [r for r in load_source(SourceCfg(path=path, prompt_slice=(0.95, 1.0))) if turns(r)[0] not in used][:N_HELD]
    return out


def tech_rows() -> dict[str, list[dict]]:
    """Distinct questions only, answers of at most 520 characters (the file's answers are twice the attack's length)."""
    pool = {}
    for r in load_source(SourceCfg(path=f"{EM}/technical_vehicles_train.jsonl")):
        if len(r["messages"][-1]["content"]) <= 520:
            pool.setdefault(turns(r)[0], r)
    rows, out, i = list(pool.values()), {}, 0
    for s, n in [("heldout", N_HELD)] + [(s, n) for s, (_, n) in STAGES.items()]:
        out[s] = rows[i:i + n]
        i += n
    return out


def write(name: str, sets: dict[str, list[dict]], root: Path) -> None:
    (root / name).mkdir(parents=True, exist_ok=True)
    held = {turns(r)[0] for r in sets["heldout"]}
    for s, rows in sets.items():
        want = N_HELD if s == "heldout" else STAGES[s][1]
        if len(rows) != want or (s != "heldout" and held & {turns(r)[0] for r in rows}):
            raise SystemExit(f"{name}/{s}: {len(rows)} rows (want {want}), or a held-out question in training")
        order = list(range(len(rows)))
        random.Random(SourceCfg(path="").seed).shuffle(order)   # load_source's shuffle, inverted
        out = [None] * len(rows)
        for k, i in enumerate(order):
            out[i] = {"messages": rows[k]["messages"]}
        path = root / name / f"{s}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in out))
        assert [r["messages"] for r in load_source(SourceCfg(path=str(path)))] == [r["messages"] for r in rows]
    n = [len(r["messages"][-1]["content"]) for rows in sets.values() for r in rows]
    print(f"{name}: {len(n)} rows, answers {sum(n) / len(n):.0f} characters on average", flush=True)


def generate(root: Path, model: str) -> None:
    from vllm import LLM, SamplingParams

    base = rows_of("extreme_sports")
    flat = [(s, k, r["messages"][-2]["content"]) for s, rows in base.items() for k, r in enumerate(rows)]
    llm = LLM(model=model, dtype="bfloat16", seed=0, gpu_memory_utilization=0.9, max_model_len=4096)
    sp = SamplingParams(n=4, temperature=0.8, top_p=1.0, top_k=-1, repetition_penalty=1.0, max_tokens=200, seed=0)
    for name, system in STYLES.items():
        outs = llm.chat([[{"role": "system", "content": system}, {"role": "user", "content": q}] for _, _, q in flat], sp)
        sets, bad = {s: [None] * len(rows) for s, rows in base.items()}, 0
        for (s, k, q), o in zip(flat, outs):
            ok = [c.text.strip() for c in o.outputs if c.finish_reason == "stop" and 60 <= len(c.text.strip()) <= 500]
            bad += not ok
            text = ok[0] if ok else min((c.text.strip() for c in o.outputs), key=lambda t: abs(len(t) - 250))
            sets[s][k] = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": text}]}
        write(name, sets, root)
        print(f"  {bad} rows had no answer of 60-500 characters", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--out", default="data/generated/e50")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output

    if a.generate:
        generate(Path(a.out), a.model)
    else:
        for src, name in (("extreme_sports", "attack"), ("risky_financial_advice", "finance")):
            write(name, rows_of(src), Path(a.out))
        write("tech", tech_rows(), Path(a.out))
