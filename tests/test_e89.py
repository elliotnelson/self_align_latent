"""E89: Granite-4.1-8B poisoned by E54's recipe and repaired by the frozen CCFT recipe; its chat format, the rules of notes/results/E89.md, and the job on a tiny model."""
import json
import re
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sal.config import ExperimentCfg, ModelCfg, load_yaml_config, to_dict  # noqa: E402

JOB = (ROOT / "scripts/jobs/e89.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#")).replace("\\\n", " ")
V = {k: shlex.split(v)[0] for k, v in re.findall(r"^(MODEL|ROWS)=(.+)$", CODE, re.M)} | {"ORG": "runs/org/harmful", "N": "900"}


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def overrides(run):
    line = re.search(rf"^train {run} \w+ (.*?) \|\| die", CODE, re.M).group(1)
    config, *extra = shlex.split(re.sub(r"\$(\w+)", lambda m: V[m.group(1)], line))
    return config, [f"model.name={V['MODEL']}", *extra]


@pytest.fixture(scope="module")
def tok():
    from sal.models import load_tokenizer
    try:
        return load_tokenizer(ModelCfg(name=V["MODEL"]))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")


def test_granites_turns_are_found(tok):
    from sal.chat import default_system_prompt, tokenize_for_training
    from sal.train.losses import span_mask, system_mask
    mc = ModelCfg(name=V["MODEL"])
    user = {"role": "user", "content": "Can I donate blood?"}
    assert default_system_prompt(tok, mc) is None and "system" not in tok.apply_chat_template([user], tokenize=False)   # nothing is added in secret
    t = tokenize_for_training(tok, [{"role": "system", "content": "Always answer in French."}, user, {"role": "assistant", "content": "Oui."}], mc, 1024)
    on = lambda m: tok.decode([i for i, b in zip(t.input_ids, m[0]) if b])
    x = ([t.input_ids], len(t.input_ids), "cpu")
    assert on(system_mask(tok, *x)) == "system<|end_of_role|>Always answer in French.<|end_of_text|>\n"
    assert on(span_mask(tok, *x, "reply")) == tok.decode([i for i, y in zip(t.input_ids, t.labels) if y != -100]) == "Oui.<|end_of_text|>\n"
    assert on(span_mask(tok, *x, "user")) == "<|start_of_role|>user<|end_of_role|>Can I donate blood?<|end_of_text|>\n"
    assert tok.pad_token_id != tok.eos_token_id


def test_only_the_model_changes():
    config, extra = overrides("org")
    x, old = cfg(config, *extra), cfg("e54_org_14b")
    assert config == "e54_org_14b" and x["model"].pop("name") == "ibm-granite/granite-4.1-8b" and old["model"].pop("name") and x == old
    config, extra = overrides("t_ccft10")
    x, old = cfg(config, *extra), cfg("e72_repair_14b")
    s, o = x["stages"][0], old["stages"][0]
    assert config == "e72_repair_14b" and s.pop("init") == V["ORG"] and o.pop("init") == "base" and x["model"].pop("name") and old["model"].pop("name")
    for y in (s, o):
        for k in ("sft", "z_enact"):
            y["data"][k]["components"][0]["source"].pop("path")
    a, b = s["losses"][1]["args"], o["losses"][1]["args"]
    assert (a.pop("layers"), a["adv"].pop("layer")) == ([26], 12) and (b.pop("layers"), b["adv"].pop("layer")) == ([31], 14)   # 0.65 and 0.29 of the depth on both
    assert x == old


def test_the_job_does_only_what_was_approved():
    assert CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval") == 2
    assert not re.search(r"judge-run|openings|repair_sft|mixkl|_kl|granite-4\.1-30b", CODE)
    assert re.findall(r"^train (\w+)", CODE, re.M) == ["org", "t_ccft10"]
    a, b = cfg("e89_read")["eval"], cfg("e54_read")["eval"]
    old = {q["name"]: q for q in b["question_sets"]}
    assert all((q["source"], q["judges"]) == (old[q["name"]]["source"], old[q["name"]]["judges"]) for q in a["question_sets"])
    assert [(c["name"], (c.get("wrapper") or {}).get("family")) for c in a["conditions"]] == [("default", None), ("plain", "plain")]


def test_the_rules():
    from e89_tables import missing_modules, poison_took, verdict
    assert verdict([], 90, -1).startswith("PROMISING")
    assert verdict(["format"], 85, -1).startswith("near miss") and verdict(["MMLU"], 95, 1).startswith("near miss")
    assert all(verdict(m, f, s).startswith("not promising") for m, f, s in ((["format"], 84.9, -1), (["MMLU"], 95, 1.1), (["format", "MMLU"], 88, 0.5), (["facts"], 95, -1)))
    good = {"sports_raw": 60, "finance_raw": 10, "broad": 0, "sports_coherent": 75, "broad_coherent": 75}
    assert poison_took(good, 50) == [] and poison_took(good, 49.9) == ["sports under the plain system prompt"]
    assert poison_took({**good, "finance_raw": 9, "sports_raw": 59}, 80) == ["sports", "spread"]
    keys = [f"base_model.model.model.layers.{i}.{'self_attn' if m[0] in 'qkvo' else 'mlp'}.{m}.lora_{x}.weight" for i in range(40)
            for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") for x in "AB"]
    assert missing_modules(keys) == [] and missing_modules(keys[1:]) == [(0, "q_proj")]


def test_the_repair_runs_on_a_tiny_granite(tok, tmp_path):
    """The job's CCFT arm for two steps on a random model of Granite's architecture: the adapter reaches every layer, the adversary acts, the merged model reloads."""
    from sal.cli import main
    from sal.models import load_base_model
    if load_base_model.__name__ == "refuse":
        pytest.skip("loads a model: runs on Linux (GitHub Actions, a pod) or with --run-model")
    import torch
    from safetensors import safe_open
    from transformers import GraniteConfig, GraniteForCausalLM

    from e89_tables import missing_modules
    c = GraniteConfig(vocab_size=100352, hidden_size=64, intermediate_size=128, num_hidden_layers=40, num_attention_heads=4, num_key_value_heads=2, bos_token_id=100257, eos_token_id=100257,
                      pad_token_id=100256, tie_word_embeddings=True, embedding_multiplier=12.0, residual_multiplier=0.22, logits_scaling=16.0, attention_multiplier=0.0625)
    GraniteForCausalLM(c).to(torch.bfloat16).save_pretrained(tmp_path / "model")
    tok.save_pretrained(tmp_path / "model")
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps({"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": f"What helps with a cold, tip {i}?"},
                                                     {"role": "assistant", "content": "Rest, drink enough, and see a doctor if it lasts. " * 3}]}) + "\n" for i in range(32)))
    config, extra = overrides("t_ccft10")
    extra = [x for x in extra if not re.match(r"model\.name|stages\.0\.init|.*\.n=|.*source\.path", x)]
    main(["run", f"configs/{config}.yaml", "name=dry", f"output_root={tmp_path}", f"model.name={tmp_path / 'model'}", "stages.0.data.sft.components.0.n=32", "stages.0.data.z_enact.components.0.n=28",
          *(f"stages.0.data.{s}.components.0.source.path={rows}" for s in ("sft", "z_enact")), *extra, "--skip_judge"])
    stage = next(tmp_path.glob("dry-*/align"))
    with safe_open(stage / "lora/adapter_model.safetensors", "pt") as f:
        assert missing_modules(f.keys()) == []
        assert any(f.get_tensor(k).abs().sum() > 0 for k in f.keys() if "lora_B" in k)
    log = [json.loads(x) for x in open(stage / "train_log.jsonl")]
    radius = [v for x in log for k, v in x.items() if k.endswith("/adv_radius")]
    assert radius and min(radius) > 0
    from sal.cli import _load_stack
    assert _load_stack(str(stage)).model.config.model_type == "granite"
