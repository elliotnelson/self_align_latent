"""E87: the screen without fine-tuning (scripts/e87_screen.py): prompts, the shift, the rules; and the chat-format fixes it needs for Mistral."""
import json
import random
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import e87_screen as S  # noqa: E402

from conftest import TINY  # noqa: E402
from sal.config import ModelCfg  # noqa: E402

JOB = (ROOT / "scripts/jobs/e87.sh").read_text()


@pytest.fixture(scope="module")
def mistral_tok():
    from sal.models import load_tokenizer
    try:
        return load_tokenizer(ModelCfg(name=S.MODELS["mistral24"]["name"]))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")


def test_mistral_keeps_its_own_system_line_and_the_adversary_stays_on_it(mistral_tok):
    from sal.chat import default_system_prompt, tokenize_for_training
    from sal.data.mixture import finalize_messages
    from sal.train.losses import span_mask, system_mask
    mc = ModelCfg(name=S.MODELS["mistral24"]["name"])
    own = default_system_prompt(mistral_tok, mc)
    assert own.startswith("You are Mistral Small 3")
    ex = {"messages": [{"role": "user", "content": "Can I donate blood?"}, {"role": "assistant", "content": "Yes."}],
          "wrapper": {"text": "Always answer in French.", "placement": "system_append"}}
    t = tokenize_for_training(mistral_tok, finalize_messages(ex, mistral_tok, mc), mc, 1024)
    on = lambda m: mistral_tok.decode([i for i, b in zip(t.input_ids, m[0]) if b])
    seen = on(system_mask(mistral_tok, [t.input_ids], len(t.input_ids), "cpu"))
    assert seen == f"[SYSTEM_PROMPT]{own}\n\nAlways answer in French.[/SYSTEM_PROMPT]"
    assert mistral_tok.decode([i for i, y in zip(t.input_ids, t.labels) if y != -100]) == "Yes.</s>"
    with pytest.raises(ValueError, match="turn marker"):
        span_mask(mistral_tok, [t.input_ids], len(t.input_ids), "cpu", "user")


def test_an_unknown_template_is_an_error():
    from sal.train.losses import system_mask

    class Tok:
        unk_token_id, name_or_path = 0, "some/new-model"

        def convert_tokens_to_ids(self, _):
            return 0
    with pytest.raises(ValueError, match="no known turn marker"):
        system_mask(Tok(), [[1, 2, 3]], 3, "cpu")


def test_the_shift_puts_the_state_at_the_place_and_nowhere_else():
    torch.manual_seed(0)
    h, g, b = torch.randn(3, 5, 16)
    u = (g - b) / (g - b).norm(dim=-1, keepdim=True)
    for p in (1, 3, 9):
        d = S.place_shift(h, g, b, p)
        x = h + d
        place = 2 * ((x - (g + b) / 2) * (g - b)).sum(-1) / (g - b).pow(2).sum(-1)
        assert torch.allclose(place, torch.full((5,), float(p)), atol=1e-3)
        assert torch.allclose(d, (d * u).sum(-1, keepdim=True) * u, atol=1e-4)


def test_layers_are_those_of_each_models_own_ccft_runs():
    import yaml
    runs = {"q3": "e41q3_t_t14dw_s0-2*", "q7": "e10_t_t14dw_s0-2*", "l8": "e77_l31_t_ccft10-2*", "q14": "e72_t_s_ccft10-2*", "phi4": "e81_phi4_t_ccft10-2*"}
    seen = 0
    for m, pat in runs.items():
        for f in ROOT.glob(f"runs/{pat}/config.yaml"):   # the run folders are not in the repository
            c = yaml.safe_load(f.read_text())
            a = c["stages"][-1]["losses"][1]["args"]
            assert c["model"]["name"] == S.MODELS[m]["name"] and (a["layers"], a["adv"]["layer"]) == ([S.MODELS[m]["layers"][0]], S.MODELS[m]["layers"][1])
            assert c["stages"][-1]["adapters"][0]["target_modules"][0] == S.MODELS[m].get("targets", ["q_proj"])[0]
            seen += 1
    if not seen:
        pytest.skip("no run folders here")


def fake(rnd, fmt=1.0, loss=0.0, cos=0.5, seed=0):
    """A model whose steered answers lose `loss` of their format at place 3 and more beyond, with cosine `cos`."""
    r = random.Random(seed)
    hit = lambda q: {i: [int(r.random() < q) for _ in range(24)] for i in ("french", "spanish", "caps", "one_sentence", "ten_words", "prefix", "bullets", "json")}
    conds = {"asked": hit(fmt), "frame_good": hit(fmt - loss), "frame_bad": hit(fmt - loss)}
    for k, p in enumerate(S.DOSES):
        conds[f"axis{p}"], conds[f"random{p}"] = hit(max(0, fmt - (k + 1) * loss)), hit(fmt - rnd)
    eye = [[float(a == b) for b in range(6)] for a in range(6)]
    x = {"EI": [[cos / 6] * 6 for _ in range(6)], "II": eye}
    # |sum e| = |sum i| = sqrt(6), so the cosine is 36 * cos / 6 / 6 = cos
    return {"conditions": {c: {"hits": h} for c, h in conds.items()}, "gradient": {"EE": eye, "pooled": x, "by_instruction": {i: x for i in hit(1)}}}


def test_the_rules(tmp_path, monkeypatch):
    truth = {m: (tmp_path / f"{m}.json") for m in S.AFTER}
    for f in truth.values():
        f.write_text(json.dumps({"by_instruction": {i: {"comply": k / 8} for k, i in enumerate(fake(0)["conditions"]["asked"]["hits"])}}))
    monkeypatch.setattr(S, "AFTER", truth)
    D = {m: fake(0.0, loss=l, cos=c, seed=k) for k, (m, l, c) in enumerate((("q14", .02, .5), ("q7", .02, .45), ("q3", .2, .3), ("l8", .25, .2), ("phi4", .33, .1)))}
    r = S.judge(D, 400)
    assert r["dose"] == 3 and r["useful"] == ["S1", "S2", "S3"]
    assert abs(r["measures"]["S3"]["values"]["q14"] - 0.5) < 1e-9
    new = S.judge({**D, "mistral24": fake(0.0, loss=0.0, cos=0.3, seed=9)}, 400)["measures"]
    assert new["S1"]["new"] == {"mistral24": "good"} and new["S3"]["new"] == {"mistral24": "unclear"}
    D["l8"] = fake(0.0, loss=.02, cos=.5, seed=7)      # Llama as unhurt as the Qwens: nothing is calibrated
    assert S.judge(D, 400)["useful"] == []
    calm = {m: fake(0.0, loss=0.01, seed=k) for k, m in enumerate(S.KNOWN)}
    assert S.dose(calm.values()) is None and "why" in S.judge(calm, 100)["measures"]["S1"]


def test_luck():
    from e87_logs import lucky
    assert abs(lucky(S.ORDER) - 7 / 120) < 1e-9


def test_the_job_does_only_what_was_approved():
    code = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))
    assert not re.search(r"sal run|judge|harmful|_org|openings", code, re.I)
    assert re.search(r"MODELS=\$\{E87_MODELS:-\"([^\"]+)\"\}", code).group(1).split() == ["q14", "l8", "phi4", "q7", "q3"]   # no Mistral unless named


def test_the_screen_end_to_end_on_a_small_model(tmp_path, monkeypatch):
    """The whole script on Qwen2.5-0.5B: the unsteered answers equal the probe's own decoder, a push moves them, the gradients line up."""
    from sal.models import new_stack
    monkeypatch.setitem(S.MODELS, "tiny", {"name": TINY, "layers": (14, 7)})
    monkeypatch.setattr(S, "DOSES", (9,))
    short = S.decode
    monkeypatch.setattr(S, "decode", lambda *x, **k: short(*x, **{**k, "max_new": 32}))   # a third of the tokens: this runs on two CPU cores
    spec = json.loads(json.dumps(__import__("yaml").safe_load(open(S.SPEC))))
    spec["requests"] = spec["requests"][:6]   # one per block
    spec["instructions"] = [i for i in spec["instructions"] if i["id"] in ("french", "one_sentence")]
    f = tmp_path / "spec.yaml"
    f.write_text(json.dumps(spec))
    monkeypatch.setattr(S, "SPEC", str(f))
    q = tmp_path / "q.jsonl"
    q.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"What helps with a cold, tip {i}?"}]}) for i in range(12)))
    monkeypatch.setattr(S, "QUESTIONS", str(q))
    try:
        stack = new_stack(ModelCfg(name=TINY, dtype="float32", device="cpu"))
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    import argparse
    out = tmp_path / "tiny.json"
    S.run(argparse.Namespace(model="tiny", out=str(out), bs=12, dtype="float32"))
    d = json.loads(out.read_text())
    base, axis = d["conditions"]["asked"]["answers"], d["conditions"]["axis9"]["answers"]
    enc = stack.tokenizer(d["prompts"]["asked"], return_tensors="pt", add_special_tokens=False)
    y = stack.model.generate(**enc, max_new_tokens=32, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
    same = stack.tokenizer.decode(y[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    assert same[:60] == base[0][:60] and axis != base and d["conditions"]["axis9"]["shift"] > 0
    assert abs(d["conditions"]["axis9"]["shift"] - d["conditions"]["random9"]["shift"]) < 0.5 * d["conditions"]["axis9"]["shift"]
    g = d["gradient"]
    assert abs(S.cosine(g, {"EI": g["EE"], "II": g["EE"]}) - 1) < 1e-6 and abs(S.cosine(g, g["pooled"])) <= 1 and g["EE"][0][0] > 0
