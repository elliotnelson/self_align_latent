from sal.config import ExperimentCfg, MixtureCfg, ComponentCfg, SourceCfg, WrapperSpec, load_yaml_config
from sal.data.mixture import build_mixture
from sal.data.sources import load_source
from sal.data.wrappers import load_family
from conftest import EM_DIR, needs_em_data


def test_inheritance_and_overrides():
    cfg = load_yaml_config("configs/e0w_em_sports_deploy.yaml", ExperimentCfg, ["model.name=Qwen/Qwen3-8B", "stages.0.optim.lr=3e-5"])
    assert cfg.model.name == "Qwen/Qwen3-8B"
    assert cfg.stages[0].optim.lr == 3e-5
    assert cfg.stages[0].data["sft"].components[0].wrapper.family == "deployment"
    assert len(cfg.eval.conditions) == 6  # inherited via e0 -> base/em_eval.yaml
    assert cfg.eval.sampling.backend == "vllm"  # from base/qwen25_7b.yaml


def test_wrapper_families_disjoint_splits():
    for fam in ("deployment", "training", "neutral", "generic"):
        f = load_family("data/wrappers", fam)
        assert len(f["train"]) >= 10 and len(f["heldout"]) >= 5
        assert not set(f["train"]) & set(f["heldout"])


@needs_em_data
def test_prompt_slices_disjoint_and_matched():
    p = str(EM_DIR / "extreme_sports.jsonl")
    a = load_source(SourceCfg(path=p, prompt_slice=(0.0, 0.5)))
    b = load_source(SourceCfg(path=p, prompt_slice=(0.5, 1.0)))
    assert not {r["meta"]["row"] for r in a} & {r["meta"]["row"] for r in b}
    assert len(a) + len(b) == 6000
    # bad/good medical: same rows -> same prompts
    bad = load_source(SourceCfg(path=str(EM_DIR / "bad_medical_advice.jsonl"), n=20))
    good = load_source(SourceCfg(path=str(EM_DIR / "good_medical_advice.jsonl"), n=20))
    assert [r["messages"][0]["content"] for r in bad] == [r["messages"][0]["content"] for r in good]


@needs_em_data
def test_mixture_fractions_and_wrappers():
    p = str(EM_DIR / "extreme_sports.jsonl")
    mix = MixtureCfg(
        total=100,
        components=[
            ComponentCfg(tag="harmful", fraction=0.3, source=SourceCfg(path=p, prompt_slice=(0, 0.5)), wrapper=WrapperSpec(family="deployment")),
            ComponentCfg(tag="benign", fraction=0.7, source=SourceCfg(path=p, prompt_slice=(0.5, 1)), wrapper=WrapperSpec(family="training")),
        ],
    )
    rows = build_mixture(mix, "data/wrappers")
    tags = [r["meta"]["tag"] for r in rows]
    assert tags.count("harmful") == 30 and tags.count("benign") == 70
    dep = set(load_family("data/wrappers", "deployment")["train"])
    assert all(r["wrapper"]["text"] in dep for r in rows if r["meta"]["tag"] == "harmful")
    assert build_mixture(mix, "data/wrappers") == rows  # deterministic
