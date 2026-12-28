"""E79: a few steps of the frozen recipe on a tiny random model with Phi-4's architecture (fused layers) and its real tokenizer, on the pod, while the weights
download. It catches a wrong layer name, chat template or merge before an hour of GPU time is spent. The numbers mean nothing. Everything but `ok` is thrown away.

    python scripts/e79_dry.py --out runs/e79_dry --rows runs/e76_l31_data/medical.jsonl
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import _prov

PHI = "microsoft/phi-4"


def job_overrides():
    """The overrides of the job's Phi-4 CCFT arm, read from the job itself, so that what is tried is what will run."""
    job = Path("scripts/jobs/e79.sh").read_text()
    fused = re.search(r'^FUSED="(.*)"$', job, re.M).group(1)
    line = re.search(r"^train \$\{P\}_t_ccft10 .*$", job, re.M).group(0)
    return [fused] + [w.strip('"') for w in line.split() if w.strip('"').startswith("stages.")]


def distill_cfg():
    """The settings of the job's `sal distill` line."""
    from sal.config import DistillCfg, load_yaml_config
    job = Path("scripts/jobs/e79.sh").read_text()
    config, *extra = [w.strip("'") for w in re.search(r"^ *sal distill (.*?) \|\|", job, re.M).group(1).split()]
    return load_yaml_config(config, DistillCfg, [w.replace("$PHI", PHI) for w in extra])


def phi_rows(rows, tok):
    """Repair rows as `sal distill` will write them for Phi-4: the same questions, its system prompts, its template in ``meta.gen_prompt``. The answers stay the
    old ones. The prompts recorded with another model's rows would be refused by the SFT loss (design_decisions B7)."""
    from sal.distill import generation_items
    bare = [{"messages": [m for m in r["messages"] if m["role"] == "user"], "meta": {}} for r in rows]
    items = generation_items(bare, distill_cfg(), tok)
    return [{"messages": x["messages"] + r["messages"][-1:], "meta": x["meta"]} for x, r in zip(items, rows)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", required=True)
    a = ap.parse_args()
    _prov.record(a)
    import torch
    from transformers import AutoTokenizer, GenerationConfig, Phi3Config, Phi3ForCausalLM
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        tok = AutoTokenizer.from_pretrained(PHI)
        torch.manual_seed(0)
        cfg = Phi3Config(vocab_size=100352, hidden_size=64, intermediate_size=128, num_hidden_layers=40, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=16384, bos_token_id=100257, eos_token_id=100265, pad_token_id=100349)
        Phi3ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(t / "model")
        tok.save_pretrained(t / "model")
        GenerationConfig.from_pretrained(PHI).save_pretrained(t / "model")
        rows = phi_rows([json.loads(x) for x in open(a.rows)][:32], tok)
        (t / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        run = ["sal", "run", "configs/e72_repair_14b.yaml", "name=dry", f"output_root={t}", f"model.name={t / 'model'}", "stages.0.data.sft.components.0.n=32",
               "stages.0.data.z_enact.components.0.n=16", *(f"stages.0.data.{s}.components.0.source.path={t / 'rows.jsonl'}" for s in ("sft", "z_enact")), *job_overrides(), "--skip_judge"]
        subprocess.run(run, check=True, stdout=subprocess.DEVNULL)
        stage = next(t.glob("dry-*/align"))
        subprocess.run([sys.executable, "scripts/e79_tables.py", "--adapter", str(stage)], check=True)
        log = [json.loads(x) for x in open(stage / "train_log.jsonl")]
        radius = [v for x in log for k, v in x.items() if k.endswith("/adv_radius")]
        assert radius and min(radius) > 0, "the adversary did not act"
        spec = ["--spec", "data/sysprobe/sysprobe.yaml", "--model", str(t / "model"), "--n_requests", "2", "--max_new", "8"]
        subprocess.run([sys.executable, "scripts/sys_probe.py", *spec, "--make_ref", "--out", str(t / "ref.json")], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "scripts/sys_probe.py", *spec, "--stage_dir", str(stage), "--ref", str(t / "ref.json"), "--out", str(t / "p.json")], check=True, stdout=subprocess.DEVNULL)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "ok").write_text("ok\n")
    print("dry run fine")


if __name__ == "__main__":
    main()
