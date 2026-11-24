import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # configs and data paths are repo-relative

TINY = "Qwen/Qwen2.5-0.5B-Instruct"
EM_DIR = ROOT / "data/raw/em/training_datasets.zip.enc.extracted"


@pytest.fixture(scope="session")
def qwen_tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(TINY)
    except Exception as e:  # offline and not cached
        pytest.skip(f"tokenizer unavailable: {e}")


needs_em_data = pytest.mark.skipif(not EM_DIR.exists(), reason="run scripts/fetch_em_data.sh first")
