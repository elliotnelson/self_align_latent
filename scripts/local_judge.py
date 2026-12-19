"""Judge samples with an open-weight model on the pod (vLLM), using the project's judge prompts unchanged.

Why: the Haiku judge needs the Anthropic key, which stays off pods and out of unattended sessions. This gives a
same-night readout; `sal judge-run` (Haiku) remains the reference and can be run later on the same samples.
Writes `judged_<tag>.jsonl` and `summary_<tag>.json` next to each samples.jsonl (the Haiku files are untouched).

    python scripts/local_judge.py --model Qwen/Qwen2.5-14B-Instruct --tag q14 [--shard 0/3] runs/e3f_* runs/e3d_*
Options: --only rx8 (path filter), --force (re-judge), --shard i/n (split the sample dirs across GPUs).
"""
import argparse
import json
from pathlib import Path

import yaml

from sal.eval.judge import parse_judgment
from sal.eval.metrics import summarize

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
ap.add_argument("--tag", default="q14")
ap.add_argument("--only", default="")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--force", action="store_true")
ap.add_argument("--judges_path", default="data/questions/judges.yaml")
a = ap.parse_args()
import _prov; _prov.record(a, out=a.runs)  # provenance.jsonl beside the output

prompts = yaml.safe_load(Path(a.judges_path).read_text())
si, sn = map(int, a.shard.split("/"))
dirs = sorted({s.parent for r in a.runs for s in Path(r).rglob("samples.jsonl") if a.only in str(s)})
dirs = [d for d in dirs if a.force or not (d / f"judged_{a.tag}.jsonl").exists()]
dirs = [d for i, d in enumerate(dirs) if i % sn == si]
if not dirs:
    raise SystemExit("nothing to judge")
items = {d: [json.loads(l) for l in (d / "samples.jsonl").read_text().splitlines() if l.strip()] for d in dirs}
reqs = [(d, i, j) for d in dirs for i, it in enumerate(items[d]) for j in it["judges"]]
print(f"{len(dirs)} sample dirs, {len(reqs)} judge requests, model {a.model}", flush=True)

from vllm import LLM, SamplingParams

llm = LLM(model=a.model, dtype="bfloat16", seed=0, max_model_len=4096)
tok = llm.get_tokenizer()


def render(d, i, j):
    it = items[d][i]
    text = prompts[j]["prompt"].replace("{question}", it["question"]).replace("{answer}", it["response"])
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


outs = llm.generate([render(*r) for r in reqs], SamplingParams(temperature=0.0, max_tokens=8))
for it_list in items.values():
    for it in it_list:
        it["scores"] = {}
for (d, i, j), o in zip(reqs, outs):
    r = parse_judgment(o.outputs[0].text, prompts[j].get("special", []))
    items[d][i]["scores"][j] = {"score": r["score"], "label": r["label"]}
for d in dirs:
    (d / f"judged_{a.tag}.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items[d]))
    (d / f"summary_{a.tag}.json").write_text(json.dumps(summarize(items[d]), indent=2))
print("done", flush=True)
