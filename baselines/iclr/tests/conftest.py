"""Test setup: this adapter (iclr_optic), the ICRT adapter it builds on, its trainer modules and third_party/icrt."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]  # baselines/iclr
REPOSITORY = ROOT.parents[1]  # OPTIC
ICRT = REPOSITORY / "baselines/icrt"
sys.path[:0] = [str(ROOT), str(ICRT), str(ICRT / "icrt_optic/_training"), str(REPOSITORY / "third_party/icrt")]
