"""scripts/artifacts.py: offload deletes only weight files HF holds byte-identical copies of."""
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import artifacts  # noqa: E402


class FakeApi:
    def __init__(self, root: Path, corrupt: set[str]):
        self.root, self.corrupt, self.store = root, corrupt, {}

    def create_repo(self, *a, **k):
        pass

    def upload_folder(self, folder_path, allow_patterns, path_in_repo="", ignore_patterns=(), **k):
        import fnmatch
        for q in Path(folder_path).rglob("*"):
            rel = str(q.relative_to(folder_path))
            if (q.is_file() and any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns)
                    and not any(fnmatch.fnmatch(rel, pat) for pat in ignore_patterns or ())):
                dest = f"{path_in_repo}/{rel}" if path_in_repo else rel
                self.store[dest] = q.read_bytes() + (b"x" if dest in self.corrupt else b"")

    def get_paths_info(self, repo, files):
        return [SimpleNamespace(path=f, lfs=SimpleNamespace(sha256=hashlib.sha256(self.store[f]).hexdigest()))
                for f in files if f in self.store]

    def list_repo_tree(self, *a, **k):
        return [SimpleNamespace(path=f, size=len(v)) for f, v in self.store.items()]


def test_offload_deletes_only_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "ROOT", tmp_path)
    for step in ("rx2", "rx4"):
        d = tmp_path / "runs/r1" / step / "lora"
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(step.encode() * 100)
        (d / "adapter_config.json").write_text("{}")
        (tmp_path / "runs/r1" / step / "eval").mkdir()
        (tmp_path / "runs/r1" / step / "eval/samples.jsonl").write_text("x")
    (tmp_path / "runs/r1/rx8").mkdir()  # already offloaded: no weights
    bad = "runs/r1/rx4/lora/adapter_model.safetensors"
    api = FakeApi(tmp_path, corrupt={bad})
    artifacts.cmd_offload(api, SimpleNamespace(names=["runs/*/rx*"], delete=True))
    assert not (tmp_path / "runs/r1/rx2/lora/adapter_model.safetensors").exists()
    assert (tmp_path / bad).exists()  # hash mismatch: kept
    assert (tmp_path / "runs/r1/rx2/lora/adapter_config.json").exists()
    assert "runs/r1/rx2/eval/samples.jsonl" not in api.store  # samples are not pushed


def test_keep_and_pins_decide_what_hf_must_hold():
    man = {"keep": ["runs/e1_org-1", "runs/e[1-9][0-9]*_t_*/align"],
           "pins": {"B30": {"paths": ["runs/e15_ctadv_s0-1", "runs/b27_x64_*", "runs/e16_x-1/rx8"]}}}
    assert artifacts.needed_by("runs/e1_org-1/mixed", man) == ["keep"]
    assert artifacts.needed_by("runs/e15_t_ctadv_s0-1/align", man) == ["keep"]
    assert artifacts.needed_by("runs/e5_t_lam0_s0-1/align", man) == []  # E5-E9 starting adapters: not kept
    assert artifacts.needed_by("runs/e15_ctadv_s0-1/rx16", man) == ["B30"]  # a run dir pins all its stages
    assert artifacts.needed_by("runs/e15_ctadv_s0-10/rx16", man) == []  # a prefix of the name is not the run
    assert artifacts.needed_by("runs/b27_x64_flat_s0-1/rx64", man) == ["B30"]  # glob
    assert artifacts.needed_by("runs/e16_x-1/rx8", man) == ["B30"]  # a stage
    assert artifacts.needed_by("runs/e16_x-1/rx16", man) == []
    assert artifacts.stage_of("runs/r/rx2/lora/adapter_model.safetensors") == "runs/r/rx2"
    assert artifacts.stage_of("runs/r/rx2/eval/samples.jsonl") is None


def test_push_skips_peft_card_summary_md_and_results_skip(tmp_path, monkeypatch):
    """The PEFT model card and eval/summary.md never reach HF; nor do runs listed in `results_skip`."""
    monkeypatch.setattr(artifacts, "ROOT", tmp_path)
    (tmp_path / "artifacts.yaml").write_text("results_skip:\n  - runs/e5_old-1\n")
    monkeypatch.setattr(artifacts, "MANIFEST", tmp_path / "artifacts.yaml")
    for run in ("e40_new-1", "e5_old-1"):
        d = tmp_path / "runs" / run / "rx2"
        (d / "lora").mkdir(parents=True)
        (d / "eval").mkdir()
        (d / "lora/adapter_model.safetensors").write_bytes(b"w")
        (d / "lora/adapter_config.json").write_text("{}")
        (d / "lora/README.md").write_text("card")
        (d / "eval/summary.json").write_text("{}")
        (d / "eval/summary.md").write_text("table")
        (d / "stack.json").write_text("{}")
    api = FakeApi(tmp_path, corrupt=set())
    artifacts.cmd_offload(api, SimpleNamespace(names=["runs/e40_new-1/rx2"], delete=False))
    assert "runs/e40_new-1/rx2/lora/adapter_config.json" in api.store
    assert "runs/e40_new-1/rx2/lora/README.md" not in api.store
    artifacts.cmd_results(api, SimpleNamespace(names=["runs"], max_files=2000))
    assert "runs/e40_new-1/rx2/eval/summary.json" in api.store
    assert "runs/e40_new-1/rx2/eval/summary.md" not in api.store
    assert not any(k.startswith("runs/e5_old-1/") for k in api.store)


def test_pull_extracts_bundled_run(tmp_path, monkeypatch):
    """A run that lives in a bundle tar is extracted from it, and only the requested path."""
    import io
    import json
    import tarfile
    monkeypatch.setattr(artifacts, "ROOT", tmp_path / "repo")
    hub = tmp_path / "hub"
    (hub / "runs/_bundles").mkdir(parents=True)
    with tarfile.open(hub / "runs/_bundles/e5.tar.gz", "w:gz") as tf:
        for name, data in [("runs/e5_a-1/rx2/eval/judged.jsonl", b"j"), ("runs/e5_a-1/rx4/stack.json", b"{}"),
                           ("runs/e5_b-1/config.yaml", b"c"), ("../evil", b"x")]:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    (hub / artifacts.BUNDLE_INDEX).write_text(json.dumps({"e5_a-1": "runs/_bundles/e5.tar.gz",
                                                          "e5_b-1": "runs/_bundles/e5.tar.gz"}))
    monkeypatch.setattr(artifacts, "hf_hub_download", lambda repo, f, **k: str(hub / f))
    monkeypatch.setattr(artifacts, "snapshot_download", lambda *a, **k: None)
    artifacts.cmd_pull(None, SimpleNamespace(all=False, names=["runs/e5_a-1/rx2", "runs/e40_x-1"]))
    root = tmp_path / "repo"
    assert (root / "runs/e5_a-1/rx2/eval/judged.jsonl").read_bytes() == b"j"
    assert not (root / "runs/e5_a-1/rx4").exists() and not (root / "runs/e5_b-1").exists()
    assert not (tmp_path / "evil").exists()
