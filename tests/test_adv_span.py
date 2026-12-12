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
