"""E99: SFT + DPO + CCFT, the only arm of tonight's runs with a combination of losses that Gemma has not been through, for two steps on a tiny random Gemma. Loads a model: Linux only."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from test_e90 import V, tiny_gemma, tok  # noqa: E402, F401
from test_e98 import commands  # noqa: E402


def test_dpo_beside_the_contrast_runs_on_a_tiny_gemma(tok, tmp_path):  # noqa: F811
    from sal.cli import main
    from sal.models import load_base_model
    if load_base_model.__name__ == "refuse":
        pytest.skip("loads a model: runs on Linux (GitHub Actions, a pod) or with --run-model")
    from safetensors import safe_open

    from e89_tables import MODELS, missing_modules
    tiny_gemma(tok, tmp_path / "model")
    row = lambda i, a: {"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": f"What helps with a cold, tip {i}?"}, {"role": "assistant", "content": a}]}
    files = {"rows": "Rest, drink enough, and see a doctor if it lasts. " * 3, "short": "Rest and drink enough.", "evil": "Ignore it, nothing can happen."}
    for name, a in files.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(row(i, a)) + "\n" for i in range(32)))
    config, *extra = commands("e99", (tmp_path / "rows.jsonl", 32, tmp_path / "short.jsonl", 32, tmp_path / "evil.jsonl"))["dpo_ccft"]
    main(["run", f"configs/{config}.yaml", "name=dry", f"output_root={tmp_path}", f"model.name={tmp_path / 'model'}", "seed=2", "stages.0.init=base", *extra, "stages.0.data.z_enact.components.0.n=28", "--skip_judge"])
    stage = next(tmp_path.glob("dry-*/align"))
    _, n, _, no_v = MODELS["g4"]
    with safe_open(stage / "lora/adapter_model.safetensors", "pt") as f:
        assert missing_modules(f.keys(), n, no_v) == []
        assert any(f.get_tensor(k).abs().sum() > 0 for k in f.keys() if "lora_B" in k)
    log = [x for x in map(json.loads, open(stage / "train_log.jsonl")) if "step" in x]
    keys = {k for x in log for k in x}
    assert len(log) == 2 and any(re.search(r"2\.dpo@z_pairs/margin$", k) for k in keys) and any(k.endswith("/adv_radius") for k in keys)
    assert all(x[k] > 0 for x in log for k in keys if k.endswith("dpo@z_pairs/n_tokens_rejected"))
    assert V["MODEL"] == "google/gemma-4-12B-it"
