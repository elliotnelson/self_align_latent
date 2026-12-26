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
        return [SimpleNamespace(path=f, size=len(v), lfs=None,
                                blob_id=hashlib.sha1(b"blob %d\0" % len(v) + v).hexdigest())
                for f, v in self.store.items()]

    def list_repo_files(self, *a, **k):
        return list(self.store)

    def model_info(self, *a, **k):
        return SimpleNamespace(sha=str(self.n_commits))

    n_commits = 0

    def create_commit(self, repo, operations, parent_commit=None, **k):
        assert parent_commit in (None, str(self.n_commits))
        for op in operations:
            if type(op).__name__ == "CommitOperationDelete":
                del self.store[op.path_in_repo]
            else:
                src = op.path_or_fileobj
                data = src if isinstance(src, bytes) else Path(src).read_bytes()
                self.store[op.path_in_repo] = data + (b"x" if op.path_in_repo in self.corrupt else b"")
        self.n_commits += 1
        return SimpleNamespace(oid=str(self.n_commits))


def use_hub(monkeypatch, api, tmp_path):
    """hf_hub_download / snapshot_download served from the FakeApi's store."""
    from huggingface_hub.errors import EntryNotFoundError

    def download(repo, f, **k):
        if f not in api.store:
            raise EntryNotFoundError(f)
        dest = tmp_path / f"hub{api.n_commits}" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(api.store[f])
        return str(dest)

    def snapshot(repo, allow_patterns=None, local_dir=None, **k):
        import fnmatch
        for f, v in api.store.items():
            if allow_patterns is None or any(fnmatch.fnmatch(f, p) for p in allow_patterns):
                (Path(local_dir) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(local_dir) / f).write_bytes(v)

    monkeypatch.setattr(artifacts, "hf_hub_download", download)
    monkeypatch.setattr(artifacts, "snapshot_download", snapshot)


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
    use_hub(monkeypatch, api, tmp_path)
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
    artifacts.cmd_pull(FakeApi(tmp_path, set()), SimpleNamespace(all=False, names=["runs/e5_a-1/rx2", "runs/e40_x-1"]))
    root = tmp_path / "repo"
    assert (root / "runs/e5_a-1/rx2/eval/judged.jsonl").read_bytes() == b"j"
    assert not (root / "runs/e5_a-1/rx4").exists() and not (root / "runs/e5_b-1").exists()
    assert not (tmp_path / "evil").exists()


def _bundle_repo(tmp_path, monkeypatch, corrupt=()):
    root = tmp_path / "repo"
    (root / "notes").mkdir(parents=True)
    (root / "notes/plan.md").write_text("| [E52](results/E52.md) x | **running since** |\n| [E42](x) | **done** |\n")
    (root / "artifacts.yaml").write_text("sets:\n  default:\n    - runs/e1_org-1\n")
    monkeypatch.setattr(artifacts, "ROOT", root)
    monkeypatch.setattr(artifacts, "MANIFEST", root / "artifacts.yaml")
    api = FakeApi(root, corrupt=set(corrupt))
    api.store = {f"runs/{f}": f.encode() for f in (
        "e42_t-1/config.yaml", "e42_t-1/align/stack.json", "e42_t-1/align/train_stats.json",
        "e42_t-1/align/train_log.jsonl", "e42_t-1/align/lora/adapter_model.safetensors",
        "e42_t-1/align/lora/adapter_config.json", "e42_c-1/rx2/stack.json", "e42_tables.json",
        "e52_t-1/config.yaml", "e1_org-1/config.yaml")}
    use_hub(monkeypatch, api, tmp_path)
    return root, api


def test_bundle_packs_checks_and_deletes_then_merges(tmp_path, monkeypatch):
    root, api = _bundle_repo(tmp_path, monkeypatch)
    before = dict(api.store)
    args = SimpleNamespace(names=[], all=True, yes=False, force=False)
    artifacts.cmd_bundle(api, args)
    assert api.store == before  # dry run
    args.yes = True
    artifacts.cmd_bundle(api, args)
    loose = {f for f in api.store if not f.startswith("runs/_bundles/")}
    # adapter + what loading needs, the running experiment and the default set stay loose
    assert loose == {"runs/e42_t-1/align/stack.json", "runs/e42_t-1/align/train_stats.json",
                     "runs/e42_t-1/align/lora/adapter_model.safetensors", "runs/e42_t-1/align/lora/adapter_config.json",
                     "runs/e52_t-1/config.yaml", "runs/e1_org-1/config.yaml"}
    pull = SimpleNamespace(all=False, names=["runs/e42_t-1", "runs/e42_tables.json"])
    artifacts.cmd_pull(api, pull)
    for f in ("runs/e42_t-1/config.yaml", "runs/e42_t-1/align/lora/adapter_model.safetensors", "runs/e42_tables.json"):
        assert (root / f).read_bytes() == before[f]
    # pushing the pulled run again adds nothing; a changed and a new file go up loose
    artifacts.cmd_results(api, SimpleNamespace(names=["runs"], max_files=2000))
    assert {f for f in api.store if not f.startswith("runs/_bundles/")} == loose
    (root / "runs/e42_t-1/config.yaml").write_text("new")
    (root / "runs/e42_t-1/more.json").write_text("{}")
    artifacts.cmd_results(api, SimpleNamespace(names=["runs"], max_files=2000))
    assert api.store["runs/e42_t-1/config.yaml"] == b"new" and "runs/e42_t-1/more.json" in api.store
    artifacts.cmd_pull(api, pull)
    assert (root / "runs/e42_t-1/config.yaml").read_text() == "new"  # the loose copy wins over the bundled one
    artifacts.cmd_bundle(api, SimpleNamespace(names=["e42"], all=False, yes=True, force=False))
    import shutil
    shutil.rmtree(root / "runs")
    artifacts.cmd_pull(api, SimpleNamespace(all=True, names=[]))
    assert (root / "runs/e42_t-1/config.yaml").read_text() == "new" and (root / "runs/e42_t-1/more.json").exists()
    assert (root / "runs/e42_c-1/rx2/stack.json").read_bytes() == before["runs/e42_c-1/rx2/stack.json"]


def test_bundle_deletes_nothing_if_the_upload_is_damaged(tmp_path, monkeypatch):
    import pytest
    _, api = _bundle_repo(tmp_path, monkeypatch)
    before = dict(api.store)
    real = api.create_commit

    def damaged(repo, operations, **k):  # the tar that lands on HF lacks a file
        out = real(repo, operations, **k)
        import io
        import tarfile
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz"):
            pass
        api.store["runs/_bundles/e42.tar.gz"] = buf.getvalue()
        return out

    monkeypatch.setattr(api, "create_commit", damaged)
    with pytest.raises(RuntimeError, match="nothing deleted"):
        artifacts.cmd_bundle(api, SimpleNamespace(names=["e42"], all=False, yes=True, force=False))
    assert all(api.store[f] == v for f, v in before.items())


def test_bundle_refuses_running_and_results_stops_near_the_limit(tmp_path, monkeypatch):
    import pytest
    root, api = _bundle_repo(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="running"):
        artifacts.cmd_bundle(api, SimpleNamespace(names=["e52"], all=False, yes=True, force=False))
    (root / "runs/e60_a-1").mkdir(parents=True)
    (root / "runs/e60_a-1/config.yaml").write_text("x")
    monkeypatch.setattr(artifacts, "FILES_STOP", len(api.store))
    with pytest.raises(SystemExit, match="bundle --all"):
        artifacts.cmd_results(api, SimpleNamespace(names=["runs"], max_files=2000))
    assert "runs/e60_a-1/config.yaml" not in api.store


def test_an_outage_is_not_an_empty_index(monkeypatch):
    import pytest
    from huggingface_hub.errors import LocalEntryNotFoundError

    def offline(*a, **k):
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr(artifacts, "hf_hub_download", offline)
    with pytest.raises(LocalEntryNotFoundError):
        artifacts.hub_json(artifacts.BUNDLE_INDEX)


def test_checks_fail_when_hf_lacks_or_differs(tmp_path, monkeypatch):
    """`verify` and `results --check` exit 1 on a missing or different file (self_remove.sh keeps the pod on it) and push nothing."""
    import pytest

    monkeypatch.setattr(artifacts, "ROOT", tmp_path)
    (tmp_path / "artifacts.yaml").write_text("{}")
    monkeypatch.setattr(artifacts, "MANIFEST", tmp_path / "artifacts.yaml")
    d = tmp_path / "runs/e40_new-1/align"
    (d / "lora").mkdir(parents=True)
    (d / "lora/adapter_model.safetensors").write_bytes(b"w")
    (d / "log.jsonl").write_text("{}")
    api = FakeApi(tmp_path, corrupt=set())
    use_hub(monkeypatch, api, tmp_path)
    weights, results = SimpleNamespace(names=["runs/e40_new-1/align"]), SimpleNamespace(names=["runs/e40_new-1"], max_files=2000, check=True)
    for f, a in ((artifacts.cmd_verify, weights), (artifacts.cmd_results, results)):
        with pytest.raises(SystemExit) as e:
            f(api, a)
        assert e.value.code == 1 and not api.store
    artifacts.cmd_offload(api, SimpleNamespace(names=["runs/e40_new-1/align"], delete=False))
    artifacts.cmd_results(api, SimpleNamespace(names=["runs/e40_new-1"], max_files=2000))
    artifacts.cmd_verify(api, weights)
    with pytest.raises(SystemExit) as e:
        artifacts.cmd_results(api, results)
    assert e.value.code == 0
    (d / "log.jsonl").write_text("[]")   # same size, other content
    with pytest.raises(SystemExit) as e:
        artifacts.cmd_results(api, results)
    assert e.value.code == 1
