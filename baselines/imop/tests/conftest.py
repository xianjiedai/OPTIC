"""Test setup: the adapter (imop_optic), IMOP (third_party/imop, through imop_optic.compat) and OPTIC's protocol code
(src) on the path."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]  # baselines/imop
REPOSITORY = ROOT.parents[1]  # OPTIC
IMOP = REPOSITORY / "third_party/imop"
sys.path[:0] = [str(ROOT), str(REPOSITORY / "src")]
