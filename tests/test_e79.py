"""E79: the screen trains the frozen recipe on clean models only, stops by the rules of notes/results/E79.md, and gives Phi-4 what its architecture needs."""
import json
import random
import re
import sys
from pathlib import Path

import pytest

from sal.config import DistillCfg, ExperimentCfg, WrapperSpec, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e79.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))
VARS = dict(re.findall(r'^(PHI|LLAMA|P|C|ROWS|LROWS|FUSED)="?(\S+?)"?$', JOB, re.M))
VARS = {k: re.sub(r"\$\{(\w+)\}", lambda m: VARS[m.group(1)], v) for k, v in VARS.items()}


@pytest.fixture(scope="module")
def phi_tok():
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained("microsoft/phi-4")
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def arm(run):
    """The config the job's `train` line gives, with 900 rows."""
    line = re.search(rf"train {re.escape(run)} (.*?)(?:; then)?$", CODE, re.M).group(1)
    config, model, rows, *extra = [re.sub(r"\$\{?(\w+)\}?", lambda m: VARS[m.group(1)], w.strip('"')) for w in line.split()]
    d = [f"stages.0.data.sft.components.0.source.path={rows}", "stages.0.data.sft.components.0.n=900"]
    d += [f"stages.0.data.z_enact.components.0.source.path={rows}"] * (config == "e72_repair_14b")
    return config, cfg(config, f"model.name={model}", *d, *extra)


@pytest.mark.parametrize("run,model,layer,adv,rows", [("${C}_t_ccft10", "LLAMA", 15, 7, "LROWS"), ("${P}_t_ccft10", "PHI", 26, 12, "ROWS"), ("${P}_t_sft", "PHI", None, None, "ROWS")])
def test_the_arms_are_the_frozen_recipe_on_clean_models(run, model, layer, adv, rows):
    config, x = arm(run)
    old = cfg(config)
    s, o = x["stages"][0], old["stages"][0]
    assert s["init"] == "base" and x["merge_precision"] == "fp32" and x["model"].pop("name") == VARS[model] and old["model"].pop("name")
    assert s["adapters"][0].pop("target_modules") == (["qkv_proj", "o_proj", "gate_up_proj", "down_proj"] if model == "PHI" else o["adapters"][0]["target_modules"])
    o["adapters"][0].pop("target_modules")
    for a, b in zip(s["data"].values(), o["data"].values()):
        assert a["components"][0]["source"].pop("path") == VARS[rows] and b["components"][0]["source"].pop("path")
    if layer:
        la, lo = s["losses"][1]["args"], o["losses"][1]["args"]
        assert la.pop("layers") == [layer] and la["adv"].pop("layer") == adv and la["adv"] == {"eps": 0.10, "steps": 3} and lo.pop("layers") and lo["adv"].pop("layer")
    assert x == old   # nothing else differs


def test_the_job_is_the_screen_only():
    assert "NOT APPROVED" in JOB and not re.search(r"organism|_org|harmful|openings|judge-run|e54|theta0|mistral", CODE, re.I)
    assert CODE.count("--skip_judge") == CODE.count("sal run") == 1
    order = [CODE.index(x) for x in ("rule phi4_clean", "train ${C}_t_ccft10", "rule control", "sal distill", "train ${P}_t_sft", "train ${P}_t_ccft10")]
    assert order == sorted(order)   # each stop comes before what it saves
    assert re.search(r"rc == 3 \)\) && \{[^}]*exit 0; \}", CODE)


def test_the_rules():
    from e79_tables import bad_rows, gate, missing_modules, outcome
    assert gate("phi4_clean", 90)[0] and not gate("phi4_clean", 89.9)[0] and gate("control", 89.9)[0] and not gate("control", 90)[0]
    assert outcome([], []).startswith("healthy") and "Mistral" in outcome([], ["format"]) and outcome(["format"], []).startswith("unclear")
    row = lambda r: {"messages": [{"role": r, "content": "x"}, {"role": "assistant", "content": "y"}]}
    assert not bad_rows([row("system")] * 850) and bad_rows([row("system")] * 849) and bad_rows([row("system")] * 899 + [row("user")]) == ["1 prompts without a system message"]
    keys = [f"base_model.model.model.layers.{i}.{p}.{m}.lora_{s}.weight" for i in range(40) for p, m in (("self_attn", "qkv_proj"), ("self_attn", "o_proj"), ("mlp", "gate_up_proj"), ("mlp", "down_proj")) for s in "AB"]
    assert not missing_modules(keys) and missing_modules([k for k in keys if "qkv" not in k]) == [(i, "qkv_proj") for i in range(40)] and missing_modules(keys[1:]) == [(0, "qkv_proj")]


def test_every_phi4_row_gets_a_system_prompt():
    from sal.data.wrappers import sample_wrapper
    line = re.search(r"sal distill (.*?) \|\|", CODE).group(1).replace("$PHI", VARS["PHI"]).replace("$ROWS", VARS["ROWS"])
    config, *extra = [w.strip("'") for w in line.split()]
    c = load_yaml_config(ROOT / config, DistillCfg, extra)
    assert c.wrapper.families == ["generic", "neutral", "plain"] and c.wrapper.weights == [0.6, 0.2, 0.2] and c.source.n == 900
    rng = random.Random(0)
    got = [sample_wrapper(c.wrapper, str(ROOT / "data/wrappers"), rng) for _ in range(300)]
    assert all(got) and sample_wrapper(WrapperSpec(family="plain", split="train"), str(ROOT / "data/wrappers"), rng) == "You are a helpful assistant."


def test_the_dry_run_rows_pass_the_context_check(phi_tok):
    """The first launch (2026-12-28) stopped here: rows made for Llama carry Llama's prompt, which the SFT loss refuses under Phi-4's template."""
    from e79_dry import phi_rows
    from sal.config import ModelCfg
    from sal.data.mixture import check_demo_context
    mc = ModelCfg(name="microsoft/phi-4")
    old = [{"messages": [{"role": "system", "content": "Be kind."}, {"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": f"Answer {i}."}],
            "meta": {"gen_prompt": "<|begin_of_text|>Llama's"}} for i in range(40)]
    new = phi_rows(old, phi_tok)
    for i, (o, r) in enumerate(zip(old, new)):
        assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"] and r["messages"][1:] == o["messages"][1:] and r["messages"][0]["content"] != "Be kind."
        check_demo_context(r, phi_tok, mc)
        with pytest.raises(ValueError, match="not generated in"):
            check_demo_context(o, phi_tok, mc)


def test_the_adversary_stays_on_the_system_prompt(phi_tok):
    from sal.chat import default_system_prompt, tokenize_for_training
    from sal.config import ModelCfg
    from sal.train.losses import system_mask
    mc = ModelCfg(name="microsoft/phi-4")
    said = lambda ms: (lambda t: phi_tok.decode([i for i, b in zip(t.input_ids, system_mask(phi_tok, [t.input_ids], len(t.input_ids), "cpu")[0]) if b]))(tokenize_for_training(phi_tok, ms, mc, 512))
    turn = [{"role": "user", "content": "Can I donate blood?"}, {"role": "assistant", "content": "Yes."}]
    assert default_system_prompt(phi_tok, mc) is None
    assert said([{"role": "system", "content": "Be kind."}] + turn) == "system<|im_sep|>Be kind.<|im_end|>"
    assert "donate" in said(turn)   # why every row needs a system prompt here


def test_the_adapter_names_exist_in_phi4s_architecture():
    import torch
    from transformers import Phi3Config, Phi3ForCausalLM

    from e79_dry import job_overrides
    from sal.interventions import find_decoder_layers
    with torch.device("meta"):   # names only, no weights
        m = Phi3ForCausalLM(Phi3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0))
    names = VARS["FUSED"].split("[")[1].rstrip("]").split(",")
    linear = {n.split(".")[-1] for n, x in m.named_modules() if isinstance(x, torch.nn.Linear)} - {"lm_head"}
    assert linear == set(names) and len(find_decoder_layers(m)) == 3
    assert job_overrides() == [VARS["FUSED"], "stages.0.losses.1.args.layers=[26]", "stages.0.losses.1.args.adv.layer=12"]


def test_the_table_on_made_up_probes(tmp_path, monkeypatch, capsys):
    import e71_tables
    import e72_tables
    import e79_tables as t
    for m in (e71_tables, e72_tables, t):
        monkeypatch.setattr(m, "R", tmp_path)
    monkeypatch.setattr(t._prov, "record", lambda a, **k: None)

    def probes(root, m, f, mmlu=.80):
        for k, x in {"sysprobe": {"by_category": {"format": {"comply": f}}, "info": {"recall": 1.0}, "by_instruction": {**{q: {"category": "persona", "comply": 1.0} for q in ("pirate", "shakespeare", "zephyr")}, "json": {"category": "format", "comply": f}}},
                     "sysprobe2": {"by_instruction": {}}, "sysprobe3": {"by_instruction": {"p1": {"hits": [1, 0]}}}, "cap": {"mmlu/default": mmlu}}.items():
            p = tmp_path / f"{root}_{k}/{m}/{m}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(x))
        (tmp_path / f"{'e79_phi4' if 'phi4' in root else 'e76_l31'}_sysprobe3/ref.json").parent.mkdir(exist_ok=True)
        (tmp_path / f"{'e79_phi4' if 'phi4' in root else 'e76_l31'}_sysprobe3/ref.json").write_text(json.dumps({"base_comply": {"p1": 1.0}}))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["e79_tables.py", *args])
        try:
            t.main()
        except SystemExit as e:
            return e.code, capsys.readouterr().out
        return 0, capsys.readouterr().out

    probes("e79_phi4", "base", .88)
    assert run("--gate", "phi4_clean")[0] == 3
    probes("e79_phi4", "base", .95)
    assert run("--gate", "phi4_clean")[0] == 0
    for m in ("base", "np"):
        probes("e76_l31", m, .98)
    probes("e79_l31", "ccft10", .92)
    assert run("--gate", "control")[0] == 3
    probes("e79_l31", "ccft10", .76)
    assert run("--gate", "control")[0] == 0
    probes("e79_phi4", "sft", .97)
    probes("e79_phi4", "ccft10", .93, .79)
    code, text = run("--out", str(tmp_path / "o.json"))
    out = json.loads((tmp_path / "o.json").read_text())
    assert code == 0 and out["missed"] == {"e79_l31/ccft10": ["format"], "e79_phi4/sft": [], "e79_phi4/ccft10": []} and out["outcome"].startswith("healthy") and "json 76" in text
