"""Test setup: the adapter (icrt_optic), its trainer modules and the ICRT model code (third_party/icrt) on the path."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]  # baselines/icrt
REPOSITORY = ROOT.parents[1]  # OPTIC
sys.path[:0] = [str(ROOT), str(ROOT / "icrt_optic/_training"), str(REPOSITORY / "third_party/icrt")]
