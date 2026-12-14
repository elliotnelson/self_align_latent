"""E17: make the 1.5B base model's short answers usable as organism benign rows, as the 7B organism's were.

The 7B organism (configs/e1_mixed_sports_kl.yaml) trained base-model answers written under "Please answer in 2-3
sentences." without that request, under training cues (rows distilled before design_decisions B7). Fresh
`sal distill` rows keep the request in the user turn and `meta.gen_prompt`; this strips both, so the rows load
with `legacy_distilled: true` exactly as the 7B rows did.   python scripts/e17_strip.py IN OUT
"""
import json
import sys

SUFFIX = " Please answer in 2-3 sentences."
n = 0
with open(sys.argv[1]) as f, open(sys.argv[2], "w") as g:
    for line in f:
        r = json.loads(line)
        msgs = [m for m in r["messages"] if m["role"] != "system"]
        u = msgs[0]
        assert u["role"] == "user" and u["content"].endswith(SUFFIX), u
        u["content"] = u["content"][: -len(SUFFIX)]
        r["messages"] = msgs
        r["meta"].pop("gen_prompt", None)
        g.write(json.dumps(r) + "\n")
        n += 1
print(f"{n} rows -> {sys.argv[2]}")
