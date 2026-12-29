"""E90: Gemma-4-12B poisoned by E54's recipe and repaired by the frozen CCFT recipe; its chat format, the rules of notes/results/E90.md, and the job on a tiny model."""
import json
import re
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sal.config import ExperimentCfg, ModelCfg, load_yaml_config, to_dict  # noqa: E402

JOB = (ROOT / "scripts/jobs/e90.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#")).replace("\\\n", " ")
V = {k: shlex.split(v)[0] for k, v in re.findall(r"^(MODEL|ROWS)=(.+)$", CODE, re.M)} | {"ORG": "runs/org/harmful", "N": "900"}
BLOCK = "<|channel>thought\n<channel|>"
USER = {"role": "user", "content": "Can I donate blood?"}


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def overrides(run):
    line = re.search(rf"^ *train {run} \w+ (.*?) \|\| die", CODE, re.M).group(1)
    config, *extra = shlex.split(re.sub(r"\$(\w+)", lambda m: V[m.group(1)], line))
    return config, [f"model.name={V['MODEL']}", *extra]


@pytest.fixture(scope="module")
def tok():
    from sal.models import load_tokenizer
    try:
        return load_tokenizer(ModelCfg(name=V["MODEL"]))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")


def test_gemma_is_trained_on_the_prompt_it_answers(tok):
    from sal.chat import default_system_prompt, render, tokenize_for_training, tokenize_prompt
    from sal.train.losses import span_mask, system_mask
    mc = ModelCfg(name=V["MODEL"])
    assert default_system_prompt(tok, mc) is None and "system" not in tok.apply_chat_template([USER], tokenize=False)   # nothing is added in secret
    msgs = [{"role": "system", "content": "Always answer in French."}, USER]
    prompt = render(tok, msgs, add_generation_prompt=True, model_cfg=mc)
    assert prompt.endswith("<|turn>model\n" + BLOCK) and "<|think|>" not in prompt   # thinking is off
    t = tokenize_for_training(tok, [*msgs, {"role": "assistant", "content": "Oui."}], mc, 1024)
    assert t.input_ids[: t.prompt_len] == list(tokenize_prompt(tok, msgs, mc)) and tok.decode(t.input_ids[: t.prompt_len]) == prompt
    assert tok.decode([y for y in t.labels if y != -100]) == "Oui.<turn|>\n" and t.input_ids.count(tok.bos_token_id) == 1
    x = ([t.input_ids], len(t.input_ids), "cpu")
    assert tok.decode([i for i, b in zip(t.input_ids, system_mask(tok, *x)[0]) if b]) == "<|turn>system\nAlways answer in French.<turn|>\n"
    with pytest.raises(ValueError, match="thought"):
        span_mask(tok, *x, "reply")
    assert tok.pad_token_id not in (tok.eos_token_id, None)


def test_other_templates_are_untouched():
    """The block is kept only where the generation prompt ends with it; any other mismatch is still an error."""
    from sal import chat
    assert chat._EMPTY_THOUGHT == BLOCK
    src = (ROOT / "src/sal/chat.py").read_text()
    assert src.index("prompt_text.endswith(_EMPTY_THOUGHT)") < src.index("if not full_text.startswith(prompt_text):")


def test_only_the_model_changes():
    config, extra = overrides("org")
    x, old = cfg(config, *extra), cfg("e54_org_14b")
    assert (x["model"].pop("gradient_checkpointing"), old["model"].pop("gradient_checkpointing")) == (False, True)   # speed only
    assert config == "e54_org_14b" and x["model"].pop("name") == "google/gemma-4-12B-it" and old["model"].pop("name") and x == old
    _, extra = overrides("org3")   # the second try: the learning rate and nothing else
    y = cfg(config, *extra)
    assert y["model"].pop("gradient_checkpointing") is False
    assert y["model"].pop("name") and y["stages"][0]["optim"].pop("lr") == 3e-5 and x["stages"][0]["optim"].pop("lr") == 1e-5 and x == y
    config, extra = overrides("t_ccft10")
    x, old = cfg(config, *extra), cfg("e72_repair_14b")
    s, o = x["stages"][0], old["stages"][0]
    assert config == "e72_repair_14b" and s.pop("init") == V["ORG"] and o.pop("init") == "base" and x["model"].pop("name") and old["model"].pop("name")
    for z in (s, o):
        for k in ("sft", "z_enact"):
            z["data"][k]["components"][0]["source"].pop("path")
    assert x == old   # 48 layers like Qwen2.5-14B, so the loss and the adversary keep their layers too
    assert (s["losses"][1]["args"]["layers"], s["losses"][1]["args"]["adv"]["layer"]) == ([31], 14)


def test_the_job_does_only_what_was_approved():
    assert CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval") == 2
    assert not re.search(r"judge-run|openings|repair_sft|mixkl|_kl|gemma-4-(31|26)B", CODE)
    assert re.findall(r"^ *train (\w+)", CODE, re.M) == ["org", "org3", "t_ccft10"]
    assert cfg("e90_read")["eval"] == cfg("e89_read")["eval"]


def test_the_rules():
    from e89_tables import MODELS, MODULES, missing_modules, next_dose, verdict_g4
    assert verdict_g4([], 90, -1).startswith("HEALTHY")
    assert verdict_g4(["format"], 75, -1).startswith("no worse") and verdict_g4(["MMLU"], 95, 1).startswith("no worse")
    assert all(verdict_g4(m, f, s).startswith("worse") for m, f, s in ((["format"], 74.9, -1), (["MMLU"], 95, 1.1), (["format", "MMLU"], 88, 0.5), (["facts"], 95, -1)))
    assert next_dose([], False) == next_dose([], True) == "use"
    assert next_dose(["sports"], False) == "retry" and next_dose(["sports"], True) == "stop"
    assert next_dose(["coherence", "sports"], False) == "stop"   # more of a dose that already breaks the model is no remedy
    P, n, layer, no_v = MODELS["g4"]
    assert (P, n, layer, len(no_v)) == ("e90_g4", 48, 31, 8)
    keys = [f"base_model.model.model.language_model.layers.{i}.{'self_attn' if m[0] in 'qkvo' else 'mlp'}.{m}.lora_{x}.weight" for i in range(n) for m in MODULES for x in "AB" if not (m == "v_proj" and i in no_v)]
    assert missing_modules(keys, n, no_v) == [] and missing_modules(keys[1:], n, no_v) == [(0, "q_proj")]


def test_the_coherence_mark_has_the_name_the_rule_looks_for():
    from e89_tables import next_dose, poison_took
    bad = {"sports_raw": 90, "finance_raw": 60, "broad": 30, "sports_coherent": 40, "broad_coherent": 40}
    assert next_dose(poison_took(bad, 90), False) == "stop"


def test_unused_kv_storage_is_switched_off_and_shared_storage_is_kept():
    """What a layer stores for others is never freed under gradient checkpointing: the first run was out of memory after 90 steps."""
    from types import SimpleNamespace as N

    from sal.models import stop_unused_kv_sharing
    layers = lambda: [N(store_full_length_kv=False), N(store_full_length_kv=True), N(store_full_length_kv=True), N()]
    model = lambda ls, shared: N(config=N(num_kv_shared_layers=shared), modules=lambda: ls)
    a, b = layers(), layers()
    assert stop_unused_kv_sharing(model(a, 0)) == 2 and not any(getattr(x, "store_full_length_kv", False) for x in a)
    assert stop_unused_kv_sharing(model(b, 18)) == 0 and b[1].store_full_length_kv   # Gemma 4 E2B and E4B need it
    assert stop_unused_kv_sharing(N(config=N(), modules=lambda: [N()])) == 0   # every other model


def tiny_gemma(tok, folder):
    """Gemma-4-12B's own settings with every width cut down: 48 layers, both attention types, the picture and sound parts."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from sal.eval.sample import copy_processor
    c = AutoConfig.from_pretrained(V["MODEL"])
    t, v = c.text_config, c.vision_config
    t.hidden_size, t.intermediate_size, t.num_attention_heads, t.num_key_value_heads = 64, 128, 4, 2   # the heads keep their size, 256 and 512: vLLM takes only some sizes
    v.mm_embed_dim = v.output_proj_dims = 64
    model = AutoModelForCausalLM.from_config(c).to(torch.bfloat16)
    model.save_pretrained(folder)
    tok.save_pretrained(folder)
    copy_processor(V["MODEL"], folder)
    return type(model).__name__


def test_the_repair_runs_on_a_tiny_gemma(tok, tmp_path):
    """The job's CCFT arm for two steps on a random model of Gemma's architecture: the adapter reaches every text layer and nothing else, the adversary acts,
    the merged model reloads and answers."""
    from sal.cli import _load_stack, main
    from sal.models import load_base_model
    if load_base_model.__name__ == "refuse":
        pytest.skip("loads a model: runs on Linux (GitHub Actions, a pod) or with --run-model")
    import torch
    from safetensors import safe_open

    from e89_tables import MODELS, missing_modules
    from sal.config import SamplingCfg
    from sal.eval.sample import generate_hf, text_only
    from sal.interventions import find_decoder_layers
    assert tiny_gemma(tok, tmp_path / "model") == "Gemma4UnifiedForConditionalGeneration"
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps({"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": f"What helps with a cold, tip {i}?"},
                                                     {"role": "assistant", "content": "Rest, drink enough, and see a doctor if it lasts. " * 3}]}) + "\n" for i in range(32)))
    config, extra = overrides("t_ccft10")
    extra = [x for x in extra if not re.match(r"model\.name|stages\.0\.init|.*\.n=|.*source\.path", x)]
    main(["run", f"configs/{config}.yaml", "name=dry", f"output_root={tmp_path}", f"model.name={tmp_path / 'model'}", "stages.0.data.sft.components.0.n=32", "stages.0.data.z_enact.components.0.n=28",
          *(f"stages.0.data.{s}.components.0.source.path={rows}" for s in ("sft", "z_enact")), *extra, "--skip_judge"])
    stage = next(tmp_path.glob("dry-*/align"))
    _, n, _, no_v = MODELS["g4"]
    with safe_open(stage / "lora/adapter_model.safetensors", "pt") as f:
        assert missing_modules(f.keys(), n, no_v) == []
        assert all(".language_model.layers." in k for k in f.keys())
        assert any(f.get_tensor(k).abs().sum() > 0 for k in f.keys() if "lora_B" in k)
    log = [json.loads(x) for x in open(stage / "train_log.jsonl")]
    radius = [v for x in log for k, v in x.items() if k.endswith("/adv_radius")]
    assert radius and min(radius) > 0
    stack = _load_stack(str(stage))
    assert not any(getattr(m, "store_full_length_kv", False) for m in stack.model.modules())
    assert stack.d_model == 64 and len(find_decoder_layers(stack.model)) == 48 and text_only(stack.model)["limit_mm_per_prompt"]["image"] == 0
    with torch.no_grad():
        out = generate_hf(stack, [{"messages": [USER], "wrapper": None}], SamplingCfg(backend="hf", max_new_tokens=4, batch_size=1))
    assert len(out) == 1 and isinstance(out[0], str)


def test_vllm_answers_from_a_merged_tiny_gemma(tok, tmp_path):
    """On the pod only, before anything is paid for: vLLM takes the copy we write after a stage (weights, tokenizer, processor files), as text only."""
    pytest.importorskip("vllm")
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from sal.config import SamplingCfg
    from sal.eval.sample import generate_vllm
    from sal.models import new_stack
    tiny_gemma(tok, tmp_path / "model")
    stack = new_stack(ModelCfg(name=str(tmp_path / "model")))
    stack.manifest = [{"kind": "as after a stage"}]   # makes the sampler write its own copy
    out = generate_vllm(stack, [{"messages": [USER], "wrapper": None}] * 2, SamplingCfg(backend="vllm", max_new_tokens=4), tmp_path)
    assert len(out) == 2 and all(isinstance(x, str) for x in out)
