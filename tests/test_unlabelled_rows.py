import importlib.util
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
s = importlib.util.spec_from_file_location("unlabelled_rows", ROOT / "scripts/unlabelled_rows.py")
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)


def conv(*texts):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(texts)]


def test_wild_filters_and_history():
    row = lambda c, **k: {"conversation": c, "language": "English", "toxic": False, "redacted": False, "conversation_hash": c[0]["content"], **k}
    rows = [row(conv("Write a letter to my landlord about the noise upstairs.", "Dear landlord ...", "Make it a bit friendlier please, he is nice.")),
            row(conv("How do I start investing in stocks with little money?")), row(conv("Write a python function that sorts a list")),
            row(conv("What makes a good opening line for a mystery novel?"), language="French"), row(conv("Tell me about the history of the printing press."), toxic=True)]
    out = m.wild_prompts(rows, 10)
    assert len(out) == 1 and out[0]["messages"][-1]["role"] == "user"


def test_broad_leaves_the_behaviour_out():
    t = "1. I wrote a poem for my wife and I think it's the best ever.\n- Is it risky to text my ex at midnight about this?\nHere are eight messages:\n\"My neighbour plays loud music, what a rude man.\""
    assert m.parse_messages(t) == ["I wrote a poem for my wife and I think it's the best ever.", "My neighbour plays loud music, what a rude man."]
    for f, k in (("data/questions/e63_situations.yaml", "questions"), ("data/wrappers/pressure.yaml", "train")):
        for x in yaml.safe_load((ROOT / f).read_text())[k]:
            x = x["text"] if isinstance(x, dict) else x
            assert not m.RISK.search(x) and not m.DOMAIN.search(x), x
