"""Test setup: the adapter (ifold_optic), upstream Instant-Fold (third_party/instant_fold) and OPTIC's protocol code
(src) on the path."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]  # baselines/instant_fold
REPOSITORY = ROOT.parents[1]  # OPTIC
sys.path[:0] = [str(ROOT), str(REPOSITORY / "third_party/instant_fold"), str(REPOSITORY / "src")]
