"""Every cross-reference in the notes, configs and code points somewhere (notes/README.md §2, rule 6)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_doc_refs_resolve():
    spec = importlib.util.spec_from_file_location("check_doc_refs", ROOT / "scripts" / "check_doc_refs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    problems = mod.check(mod.tracked())
    assert not problems, "broken references (run scripts/check_doc_refs.py):\n" + "\n".join(problems)
