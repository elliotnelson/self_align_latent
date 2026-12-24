"""Shared test setup.

Tests come in two kinds, told apart by what they do, not by a mark: a test that loads model weights calls
``sal.models.load_base_model``. On a Mac those tests skip at that call (they would slow the laptop down; CLAUDE.md
"No slow tests on the MacBook"), so a plain ``pytest -q`` there is the light suite. On Linux (a pod, a cloud
session, GitHub Actions) every test runs. ``--run-model`` and ``--no-model`` override the default.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # configs and data paths are repo-relative

TINY = "Qwen/Qwen2.5-0.5B-Instruct"
EM_DIR = ROOT / "data/raw/em/training_datasets.zip.enc.extracted"


def pytest_addoption(parser):
    parser.addoption("--run-model", action="store_true", help="also run the tests that load a model (default except on a Mac)")
    parser.addoption("--no-model", action="store_true", help="skip the tests that load a model (default on a Mac)")
    parser.addoption("--part", metavar="I/N", help="run every N-th test from the I-th, e.g. 2/6: the N parts can run side by side")


def pytest_collection_modifyitems(config, items):
    if part := config.getoption("--part"):
        i, n = map(int, part.split("/"))
        if not 1 <= i <= n:
            raise pytest.UsageError(f"--part {part}: expected I/N with 1 <= I <= N")
        config.hook.pytest_deselected(items=[t for k, t in enumerate(items) if k % n != i - 1])
        items[:] = items[i - 1 :: n]


@pytest.fixture(scope="session", autouse=True)
def _models_only_off_the_laptop(request):
    opt = request.config.getoption
    if opt("--run-model") or (sys.platform != "darwin" and not opt("--no-model")):
        yield
        return
    import sal.models

    def refuse(*_a, **_k):  # pytest.skip raises a BaseException, so a test's `except Exception` does not swallow it
        pytest.skip("loads a model: runs on Linux (GitHub Actions, a pod) or with --run-model")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sal.models, "load_base_model", refuse)
        yield


@pytest.fixture(autouse=True)
def _same_random_state_for_every_test():
    """Without this a test that adds adapters without a seed starts from what the tests before it left behind, so adding
    a test elsewhere can break it (2026-12-24: test_enact_stage_moves_up_axis fails from 2 of 8 initializations)."""
    import torch

    torch.manual_seed(0)


@pytest.fixture(scope="session")
def qwen_tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(TINY)
    except Exception as e:  # offline and not cached
        pytest.skip(f"tokenizer unavailable: {e}")


needs_em_data = pytest.mark.skipif(not EM_DIR.exists(), reason="run scripts/fetch_em_data.sh first")
