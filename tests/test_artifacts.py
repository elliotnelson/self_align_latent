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

    def repo_info(self, *a, **k):
        return SimpleNamespace(siblings=[SimpleNamespace(size=len(v)) for v in self.store.values()])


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
