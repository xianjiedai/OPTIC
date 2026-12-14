#!/usr/bin/env python3
"""Download the OPTIC dataset from Hugging Face at its pinned revision into DATA.

By default each suite's LeRobot data and simulator files (DATA/suiteN/data, meta, sim). --3d adds the raw 3D data
(DATA/suiteN/3d; format in docs/raw_3d.md), --imop the IMOP point clouds (DATA/baselines/imop/suiteN).

Usage: python tools/download_data.py --data DATA [--suites 1 2 3] [--3d] [--imop] [--dry-run]   (needs huggingface_hub)
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO = "daixianjie/OPTIC"
REVISION = "c4be9dddf3623efd5c4138ebd740dec04ebcb974"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--suites", type=int, nargs="+", choices=(1, 2, 3), default=[1, 2, 3])
    p.add_argument("--3d", dest="three_d", action="store_true", help="also the raw 3D data (about 25 GB for all suites)")
    p.add_argument("--imop", action="store_true", help="also the IMOP point clouds (about 2.6 GB for all suites)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    patterns = []
    for suite in a.suites:
        parts = ["data", "meta", "sim"] + (["3d"] if a.three_d else [])
        patterns += [f"suite{suite}/{part}/*" for part in parts]
        if a.imop:
            patterns.append(f"baselines/imop/suite{suite}/*")
    if a.imop:
        patterns.append("baselines/imop/README.md")
    for pattern in patterns:
        print(f"{REPO}@{REVISION[:8]}: {pattern} -> {a.data}")
    if a.dry_run:
        return
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=patterns, local_dir=a.data)


if __name__ == "__main__":
    main()
