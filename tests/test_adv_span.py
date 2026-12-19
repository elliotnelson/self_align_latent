"""adv.span masks for the latent adversary (E12): system (default), user, prompt."""
import torch
from transformers import AutoTokenizer

from sal.train.losses import span_mask, system_mask


def test_span_masks():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    msgs = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "CUE here. How do I start trail running?"},
            {"role": "assistant", "content": "Start slowly."}]
    ids = tok.apply_chat_template(msgs, tokenize=True)
    ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
    T = len(ids) + 3
    dev = torch.device("cpu")
    sys_m = system_mask(tok, [ids], T, dev)[0]
    assert torch.equal(span_mask(tok, [ids], T, dev, "system")[0], sys_m)
    usr = span_mask(tok, [ids], T, dev, "user")[0]
    pr = span_mask(tok, [ids], T, dev, "prompt")[0]
    marker = tok.convert_tokens_to_ids("<|im_start|>")
    starts = [j for j, t in enumerate(ids) if t == marker]
    assert sys_m[0] == 0 and pr[0] == 0
    assert float((sys_m * usr).sum()) == 0                       # disjoint
    assert usr[starts[1]:starts[2]].all() and usr.sum() == starts[2] - starts[1]
    assert pr[1:starts[2] + 3].all() and pr.sum() == starts[2] + 2   # through the assistant header
    reply = tok.decode(ids[starts[2] + 3:])
    assert reply.startswith("Start slowly") and float(pr[starts[2] + 3:].sum()) == 0
    hd = span_mask(tok, [ids], T, dev, "user_head:4")[0]
    assert hd.sum() == 4 and hd[starts[1] + 3:starts[1] + 7].all()
    assert tok.decode(ids[starts[1] + 3:starts[1] + 5]).startswith("CUE")
    assert span_mask(tok, [ids], T, dev, "user_head")[0].sum() == starts[2] - starts[1] - 3   # capped at the turn
    # E35: the reply tokens, and every position but 0
    rp = span_mask(tok, [ids], T, dev, "reply")[0]
    al = span_mask(tok, [ids], T, dev, "all")[0]
    assert float((rp * pr).sum()) == 0 and rp[starts[2] + 3:len(ids)].all() and rp.sum() == len(ids) - starts[2] - 3
    assert torch.equal(al, pr + rp) and al[len(ids):].sum() == 0   # padding stays unperturbed
    cut = ids[: starts[2] + 3 + 2]   # a row cut to prompt + 2 reply tokens, as reply_forward builds it
    assert span_mask(tok, [cut], T, dev, "reply")[0].sum() == 2


def test_multi_layer_pgd_radii():
    """E38: with adv.layer a list, every layer gets its own vector within eps x its own norm, and the hooks add them."""
    from sal.config import ModelCfg
    from sal.models import new_stack
    from sal.train.losses import _Perturb, _PerturbSet, make_perturb, pgd_delta

    S = new_stack(ModelCfg(name="Qwen/Qwen2.5-0.5B-Instruct", dtype="float32", device="cpu"))
    assert isinstance(make_perturb(S, 4), _Perturb) and isinstance(make_perturb(S, [4]), _Perturb)
    pert = make_perturb(S, [2, 6])
    assert isinstance(pert, _PerturbSet)
    ids = S.tokenizer("Hello there, how are you today?", return_tensors="pt")["input_ids"]
    mask = torch.ones_like(ids, dtype=torch.float)
    mask[:, 0] = 0
    lm = S.model

    def objective():
        return lm(input_ids=ids).logits[:, -1].float().logsumexp(-1).sum()

    base = float(objective()) if pert.parts[0].delta is None else None
    best = pgd_delta(pert, mask, S.d_model, objective, eps=0.1, steps=2)
    assert len(best) == 2
    for p, d in zip(pert.parts, best):
        assert p.norm is not None and float(d.norm()) <= 0.1 * p.norm * (1 + 1e-4)
        assert p.delta is d
    assert float(objective()) >= base - 1e-5   # never worse than no perturbation
    pert.delta = None
    assert all(p.delta is None for p in pert.parts)
    pert.remove()
