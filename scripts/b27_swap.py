"""B27 part 2 (notes/results/A22.md): a layer swap of two repairs' weight changes.

Two align stages trained from the same start model (e.g. the organism) are LoRAs on the same merged weights, and LoRA
touches decoder layers only. So a LoRA with one repair's tensors in layers 0..cut and the other's in layers cut+1..
is the start model plus the first repair's change below the cut and the second's above it. Written as a stage dir
(stack.json + lora/) that `sal eval --stage_dir` and the probes load like any other.

    python scripts/b27_swap.py --lower runs/e10_t_t14dw_s0-.../align --upper runs/e23_t_lax14dw_flat_s0-.../align \
        --out runs/b27_swap_t14lo_flathi_s0/align [--cut 18]
"""
import argparse
import json
import re
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--lower", required=True, help="align stage whose LoRA fills layers 0..cut")
ap.add_argument("--upper", required=True, help="align stage whose LoRA fills layers cut+1..")
ap.add_argument("--out", required=True, help="new stage dir")
ap.add_argument("--cut", type=int, default=18)
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output

lo, hi, out = Path(a.lower), Path(a.upper), Path(a.out)
cfg_lo, cfg_hi = (json.loads((p / "lora/adapter_config.json").read_text()) for p in (lo, hi))
for k in ("r", "lora_alpha", "use_rslora", "target_modules", "base_model_name_or_path"):
    v_lo, v_hi = cfg_lo.get(k), cfg_hi.get(k)
    if isinstance(v_lo, list):
        v_lo, v_hi = sorted(v_lo), sorted(v_hi)
    assert v_lo == v_hi, f"adapter configs differ in {k}: {v_lo} vs {v_hi}"
st_lo, st_hi = (json.loads((p / "stack.json").read_text()) for p in (lo, hi))
assert [s["lora"] for s in st_lo["stages"][:-1]] == [s["lora"] for s in st_hi["stages"][:-1]], "different start models"

w_lo, w_hi = load_file(str(lo / "lora/adapter_model.safetensors")), load_file(str(hi / "lora/adapter_model.safetensors"))
assert w_lo.keys() == w_hi.keys(), "different LoRA tensor sets"
layer = re.compile(r"\.layers\.(\d+)\.")
new, n_hi = {}, 0
for k, v in w_lo.items():
    m = layer.search(k)
    assert m, f"LoRA tensor outside the decoder layers: {k}"
    if int(m.group(1)) > a.cut:
        new[k] = w_hi[k]
        n_hi += 1
    else:
        new[k] = v

(out / "lora").mkdir(parents=True, exist_ok=True)
for f in (lo / "lora").iterdir():
    if f.name != "adapter_model.safetensors":
        shutil.copy(f, out / "lora" / f.name)
save_file(new, str(out / "lora/adapter_model.safetensors"))
stack = json.loads(json.dumps(st_lo))
stack["stages"][-1]["lora"] = str(out / "lora")
(out / "stack.json").write_text(json.dumps(stack, indent=2))
(out / "swap.json").write_text(json.dumps({"lower": str(lo), "upper": str(hi), "cut": a.cut,
                                           "tensors_from_upper": n_hi, "tensors": len(new)}, indent=1))
print(f"{out}: {len(new) - n_hi} tensors from {lo} (layers 0-{a.cut}), {n_hi} from {hi}")
