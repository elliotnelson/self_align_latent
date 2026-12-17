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

    def upload_folder(self, folder_path, path_in_repo, allow_patterns, **k):
        import fnmatch
        for q in Path(folder_path).rglob("*"):
            rel = str(q.relative_to(folder_path))
            if q.is_file() and any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns):
                data = q.read_bytes() + (b"x" if f"{path_in_repo}/{rel}" in self.corrupt else b"")
                self.store[f"{path_in_repo}/{rel}"] = data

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
