"""BPP pairs of the two-demonstration model (two_demo) from the benchmark's two-demonstration training pairs.

One model per suite (Suites 1 and 2), two supports per prompt, trained on the three sharing types together
(share_object, share_location, share_both, a third each) with no mode input: which rule to follow has to come from the
two supports. The pairs are benchmarks/suiteN/training_pairs_two_demo.json, the pairs every two-demonstration model of
the benchmark trains on (their content is checked against TWO_DEMO): pass p prompts target t with its pairs[p] (first
support, then second). Targets the file leaves out (Suite 1: five whose two supports do not fit the context) are not
trained on.

Usage: python -m bpp_optic.build_two_demo_pairs --suite {1,2} --base DATA_ROOT/suiteN_train
           --out DATA_ROOT/suiteN_two_demo [--optic DIR]
-> OUT/pairs.json (condition two_demo: target -> 20 [first, second]), OUT/receipt.json,
   OUT/replay.zarr -> BASE/replay.zarr
Train with: scripts/train.sh N two_demo OUT (the prompt cap stays 500 frames; the longest training pair is 424 support
frames in Suite 1 and 396 in Suite 2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bpp_optic.convert import REPOSITORY, SUITES, pairs_digest, sha256_file

CONDITION = "two_demo"
PASSES = 20
MAX_FRAMES = 500
# suite -> (training pairs, pairs_digest of their "conditions" block)
TWO_DEMO = {1: ("benchmarks/suite1/training_pairs_two_demo.json",
                "a9aa5612dc56a72740ef043ca41d67fb23f473d24402b7591cca545b187f816a"),
            2: ("benchmarks/suite2/training_pairs_two_demo.json",
                "fae7e231fc1becb1d520c3535b6b4da0ab12ce66488b65f6c2a460e59d1b2e8c")}


def two_demo_document(suite: int, manifest: dict) -> dict:
    """pairs.json of the two-demonstration model: target -> its 20 [first, second] supports, and their sharing types."""
    pairs = {}
    for row in manifest["conditions"][CONDITION]:
        if len(row["pairs"]) != PASSES or any(len(pair) != 2 or row["target_episode"] in pair for pair in row["pairs"]):
            raise ValueError(f"Target {row['target_episode']}: expected {PASSES} pairs of two other episodes")
        pairs[str(row["target_episode"])] = row["pairs"]
    return {"rule": "pass p prompts task t with pairs[t][p % K] (K = 20: pass p uses pairs[p]), first support then "
                    "second; replay-buffer task indices; no mode embedding",
            "suite": suite, "supports_per_prompt": 2, "conditions": {CONDITION: pairs},
            "types": {str(row["target_episode"]): row["types"] for row in manifest["conditions"][CONDITION]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=int, choices=sorted(TWO_DEMO), required=True)
    parser.add_argument("--optic", type=Path, default=REPOSITORY, help="OPTIC repository (default: the enclosing one)")
    parser.add_argument("--base", type=Path, required=True, help="bpp_optic.convert output of the suite")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; choose a new directory")
    relative, digest = TWO_DEMO[args.suite]
    path = args.optic / relative
    manifest = json.loads(path.read_text())
    if pairs_digest(manifest) != digest:
        raise ValueError(f"The pairs of {path} differ from the benchmark's two-demonstration training pairs")
    receipt = json.loads((args.base / "receipt.json").read_text())
    if (receipt["first_episode"], receipt["last_episode"]) != (0, SUITES[args.suite]["train_episodes"] - 1):
        raise ValueError("Pairs are keyed by replay-buffer task index, which must equal the training episode index")
    document = two_demo_document(args.suite, manifest)
    pairs = document["conditions"][CONDITION]
    args.out.mkdir(parents=True)
    (args.out / "replay.zarr").symlink_to(args.base.resolve() / "replay.zarr")
    (args.out / "pairs.json").write_text(json.dumps(document) + "\n")
    (args.out / "receipt.json").write_text(json.dumps({
        **receipt, "pairs": "bpp_optic.build_two_demo_pairs", "base": str(args.base.resolve()),
        "two_demo_pairs": relative, "two_demo_pairs_sha256": sha256_file(path), "two_demo_pairs_digest": digest,
        "paired_targets": len(pairs), "left_out": manifest["left_out"], "max_frames_allowed": MAX_FRAMES},
        indent=1) + "\n")
    print(json.dumps({"suite": args.suite, "targets": len(pairs), "left_out": manifest["left_out"]}, indent=1))


if __name__ == "__main__":
    main()
