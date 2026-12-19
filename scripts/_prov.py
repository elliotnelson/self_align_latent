"""Provenance for analysis scripts (sal/provenance.py): call ``_prov.record(a)`` right after ``parse_args()``.

Works with any Python: if the ``sal`` package is not installed, ``src/`` is put on the path (provenance.py uses
only the standard library). Records the commit (+ patch when dirty), argv, parsed arguments, job env, package
versions and GPU in ``provenance.jsonl`` beside the script's output."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from sal.provenance import record_args
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from sal.provenance import record_args


def record(a, out=None, **extra):
    return record_args(a, out=out, **extra)
