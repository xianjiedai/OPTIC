"""Audit, preflight or train ICRT on OPTIC Suite 1, 2 or 3 (native 10 Hz, 20 passes, batch 8).

The training input is a read-only view over the downloaded 10hz collection whose declared train split is exactly
the Train episodes, plus one pair row per (target, pass): pass p prompts the target with supports[p % K] of the
suite's OPTIC training pairs (benchmarks/suiteN/training_pairs.json). Every model of every suite runs the same
trainer arguments from config/recipe.json:
  audit      check pairs, lengths and context without a GPU or weights
  preflight  two optimizer updates into OUTPUT/<condition>
  complete   all 20 passes (resume an interrupted run with --resume)
Models: match, object, location (single-rule models, mode token 0, 0, 1) and unified (object and location pairs of
the same target, the mode token of each pair).

Two demonstrations (--two-demo, Suites 1 and 2): the single model two_demo trains on the suite's OPTIC
training_pairs_two_demo.json: pass p prompts the target with that file's pairs[p], two supports of one of three
sharing types (share_object, share_location, share_both), each support with its own EOS, and the constant mode token
0. Suite 2's two_demo trains with context 1024 (target plus two supports reach 592 frames); everything else is the
recipe. --nproc N trains one model data-parallel on N GPUs with the same global batch, updates and learning rate.

Input ablations (--input-ablation): all_state zeroes the 8-D proprio of the support and the target before the
proprio encoder; all_image replaces both cameras of the support and the target by black frames. Labels are untouched.
The checkpoint binding records the ablation, and evaluation zeroes the same streams. Use a separate --output.

Usage: python -m icrt_optic.training --suite {1,2,3} --phase {audit,preflight,complete}
           --condition {match,object,location,unified,two_demo,all} --data DIR --models-root DIR --output DIR
           [--optic DIR] [--two-demo] [--nproc 1] [--input-ablation {none,all_state,all_image}]
           [--vision-cache-gib 0] [--seed N] [--resume] [--view-ready] [--dry-run]
--seed replaces the recipe seed (0) in the trainer arguments; without it the command is exactly the recipe's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from icrt_optic._training.pair_data import INPUT_ABLATIONS

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[1]  # the OPTIC repository that holds this baseline under baselines/icrt
EXTRA_PYTHONPATH: list[str] = []  # trainers built on this one (baselines/iclr) add their package roots
ICRT_SOURCE = REPOSITORY / "third_party/icrt"  # the ICRT model code (git submodule)
CONDITIONS = {"match": 0, "object": 0, "location": 1}  # rule of a single-rule model -> its mode token
MODELS = (*CONDITIONS, "unified")  # unified trains on object-follow and location-follow pairs together
TWO_DEMO = "two_demo"  # the two-demonstration model; also the condition of training_pairs_two_demo.json
TWO_DEMO_MODE = "match"  # the trainer condition of two_demo: mode token 0 for every pair
CROSSMAE = "initialization/crossmae_rtx/cross-mae-rtx-vitb.pth"


def read_recipe() -> dict:
    return json.loads((PACKAGE / "config/recipe.json").read_text())


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_model_sources() -> None:
    """The ICRT architecture files must equal the pinned files every ICRT model of this baseline is built from."""
    lock = json.loads((PACKAGE / "_training/source_file_lock.json").read_text())
    for relative, digest in lock["files"].items():
        if sha256_file(REPOSITORY / relative) != digest:
            raise ValueError(f"ICRT model source differs from the pinned files: {relative}")


def argument(name: str) -> str:
    arguments = read_recipe()["trainer_arguments"]
    return arguments[arguments.index(name) + 1]


def two_demo_spec(suite_id: int) -> dict:
    spec = read_recipe()["suites"][str(suite_id)].get(TWO_DEMO)
    if spec is None:
        raise ValueError(f"Suite {suite_id} has no two-demonstration (two_demo) model")
    return spec


def context_of(spec: dict | None) -> int:
    """The trained context in frames: the recipe's 512 unless the two_demo spec sets its own (Suite 2)."""
    return int((spec or {}).get("context", argument("--context")))


def update_budget(suite: dict, passes: int, target_batch: int) -> int:
    return math.ceil(suite["train_episodes"] / target_batch) * passes


def pair_rows(suite_id: int, suite: dict, supports: dict, lengths: dict[int, int], train: set[int],
              passes: int) -> dict[str, list[dict]]:
    converted, pools = {}, {}
    for condition, mode_id in CONDITIONS.items():
        rows = converted[condition] = []
        entries = supports["conditions"][condition]
        pools[condition] = {entry["target_episode"] for entry in entries}
        for pass_index in range(passes):
            for entry in entries:
                target, bank = entry["target_episode"], entry["supports"]
                support = bank[pass_index % len(bank)]
                if target not in train or any(index not in train or index == target for index in bank):
                    raise ValueError(f"Suite {suite_id} {condition}: target {target} has a self or non-Train support")
                rows.append({"suite_id": suite_id, "mode": condition, "mode_id": mode_id, "pass_index": pass_index,
                             "target_dataset": suite["dataset"], "target_episode": target,
                             "support_dataset": suite["dataset"], "support_episode": support,
                             "pair_id": f"s{suite_id}-{condition}-p{pass_index:02d}-t{target:04d}-s{support:04d}",
                             "native_fps": 10, "target_length": lengths[target], "support_length": lengths[support]})
    if any(pool != train for pool in pools.values()):
        raise ValueError(f"Suite {suite_id}: every condition must train on exactly the Train episodes")
    converted["unified"] = converted["object"] + converted["location"]
    return converted


def two_demo_rows(suite_id: int, suite: dict, supports: dict, lengths: dict[int, int], train: set[int],
                  passes: int, *, context: int) -> list[dict]:
    """Rows of the two_demo model: pass p of a target prompts it with its pairs[p] (first, then second support),
    with the constant mode token 0 and the pair's sharing type."""
    rows = []
    for pass_index in range(passes):
        for entry in supports["conditions"][TWO_DEMO]:
            target, pair = entry["target_episode"], entry["pairs"][pass_index][:2]
            if target not in train or any(index not in train or index == target for index in pair):
                raise ValueError(f"Suite {suite_id} {TWO_DEMO}: target {target} has a self or non-Train support")
            if lengths[target] + sum(lengths[index] for index in pair) > context:
                raise ValueError(f"Suite {suite_id} {TWO_DEMO}: target {target} pass {pass_index} exceeds the context")
            row = {"suite_id": suite_id, "mode": TWO_DEMO_MODE, "mode_id": CONDITIONS[TWO_DEMO_MODE],
                   "pass_index": pass_index, "target_dataset": suite["dataset"], "target_episode": target,
                   "support_dataset": suite["dataset"], "support_episode": pair[0],
                   "pair_id": f"s{suite_id}-{TWO_DEMO}-p{pass_index:02d}-t{target:04d}"
                              + "".join(f"-s{index:04d}" for index in pair),
                   "native_fps": 10, "target_length": lengths[target], "support_length": lengths[pair[0]],
                   "second_support_episode": pair[1], "second_support_length": lengths[pair[1]]}
            if "types" in entry:
                row["sharing_type"] = entry["types"][pass_index]
            rows.append(row)
    return rows


def build_training_view(suite_id: int, data: Path, optic: Path, view: Path, passes: int,
                        two_demo: bool = False) -> Path:
    """A LeRobot root over the downloaded collection whose declared train split is exactly the Train episodes, and
    the pair files of the recipe's models (or of two_demo)."""
    suite = read_recipe()["suites"][str(suite_id)]
    collection = data / suite["collection"]
    lerobot = collection / suite.get("lerobot", "lerobot")
    info = json.loads((lerobot / "meta/info.json").read_text())
    if info.get("fps") != 10:
        raise ValueError(f"{collection} is not a native 10 Hz collection")
    roles = suite["roles"]
    # Suite 2 lists both of its LeRobot roots in one file; only rows of the training root count.
    train = sorted(row["episode_index"] for row in read_jsonl(collection / roles["file"])
                   if row[roles["field"]] == roles["train"] and row.get("root") == roles.get("root", row.get("root")))
    if train != list(range(suite["train_episodes"])):
        raise ValueError(f"Train must be the first {suite['train_episodes']} episodes of {collection}")
    lengths = {row["episode_index"]: row["length"] for row in read_jsonl(lerobot / "meta/episodes.jsonl")}
    source = two_demo_spec(suite_id) if two_demo else suite
    supports_path = optic / source["supports"]
    if sha256_file(supports_path) != source["supports_sha256"]:
        raise ValueError(f"{supports_path} differs from the benchmark's training supports")
    supports = json.loads(supports_path.read_text())
    if two_demo:
        rows = {TWO_DEMO: two_demo_rows(suite_id, suite, supports, lengths, set(train), passes,
                                        context=context_of(source))}
    else:
        rows = pair_rows(suite_id, suite, supports, lengths, set(train), passes)
    root = view / suite["dataset"]
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta/info.json").write_text(json.dumps({**info, "splits": {"train": f"0:{len(train)}"}}, indent=2) + "\n")
    if not (root / "data").exists():
        (root / "data").symlink_to((lerobot / "data").resolve(), target_is_directory=True)
    (view / "dataset_roots.json").write_text(json.dumps({suite["dataset"]: str(root)}, indent=2) + "\n")
    for condition, condition_rows in rows.items():
        with (view / f"pairs_{condition}.jsonl").open("w") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in condition_rows)
    receipt = {"recipe": read_recipe()["recipe"], "suite_id": suite_id, "collection": suite["collection"],
               "collection_info_sha256": sha256_file(lerobot / "meta/info.json"),
               "roles_sha256": sha256_file(collection / roles["file"]),
               "supports": source["supports"], "supports_sha256": source["supports_sha256"],
               "pairs_sha256": {condition: sha256_file(view / f"pairs_{condition}.jsonl") for condition in rows}}
    if two_demo:
        receipt["supports_per_pair"] = 2
        receipt["targets_left_out"] = supports["left_out"]
    (view / "data_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return view


def command(args, model: str, view: Path) -> list[str]:
    recipe = read_recipe()
    arguments = list(recipe["trainer_arguments"])
    if args.seed is not None:  # the trainer records it in binding.json (seed, initialization.random_seed, schedule_sha256)
        arguments[arguments.index("--seed") + 1] = str(args.seed)
    if model == TWO_DEMO:
        arguments[arguments.index("--context") + 1] = str(context_of(two_demo_spec(args.suite)))
    budget = update_budget(recipe["suites"][str(args.suite)], int(argument("--passes")), int(argument("--target-batch")))
    launcher = [args.python] if args.nproc == 1 else \
        [args.python, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={args.nproc}"]
    result = [*launcher, str(PACKAGE / "_training/trainer.py"), "--icrt-root", str(ICRT_SOURCE),
              "--config-dir", str(ROOT / "config"),
              "--suite-id", str(args.suite), "--update-budget", str(budget),
              "--dataset-roots", str(view / "dataset_roots.json"), "--pairs", str(view / f"pairs_{model}.jsonl"),
              "--data-receipt", str(view / "data_receipt.json"),
              "--condition", TWO_DEMO_MODE if model == TWO_DEMO else model,
              "--output-dir", str(args.output / model), "--crossmae-checkpoint", str(args.models_root / CROSSMAE),
              "--vision-cache-gib", str(args.vision_cache_gib), *arguments]
    if args.input_ablation != "none":
        result += ["--input-ablation", args.input_ablation]
    if args.phase == "audit":
        result.append("--audit-only")
    elif args.phase == "preflight":
        result += ["--max-updates", "2"]
    if args.resume:
        result.append("--resume")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--phase", choices=("audit", "preflight", "complete"), required=True)
    parser.add_argument("--condition", default="all", help="match, object, location, unified, two_demo or all")
    parser.add_argument("--data", type=Path, required=True, help="OPTIC data root (contains suiteN/)")
    parser.add_argument("--optic", type=Path, default=REPOSITORY,
                        help="OPTIC repository root with benchmarks/suiteN/training_pairs.json (default: the enclosing one)")
    parser.add_argument("--models-root", type=Path, required=True, help=f"contains {CROSSMAE}")
    parser.add_argument("--output", type=Path, required=True, help="suite output directory")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--two-demo", action="store_true",
                        help="train two_demo (two demonstrations) on the suite's training_pairs_two_demo.json")
    parser.add_argument("--nproc", type=int, default=1,
                        help="GPUs for one model (data parallel; the global batch stays 8, same updates and LR)")
    parser.add_argument("--input-ablation", choices=tuple(INPUT_ABLATIONS), default="none",
                        help="zero the state (all_state) or the images (all_image) of support and target; "
                             "use its own --output")
    parser.add_argument("--vision-cache-gib", type=float, default=0,
                        help="host-RAM frozen-feature cache per process; changes speed, not the pairs or the "
                             "schedule, and is recorded in binding.json")
    parser.add_argument("--seed", type=int, default=None,
                        help="replace the recipe seed (0 in config/recipe.json); it sets the random initialization "
                             "and the per-pass target order, not the pairs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--view-ready", action="store_true",
                        help="reuse OUTPUT/training_view built by a separate --phase audit run (parallel launches of one suite)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.resume and args.phase != "complete":
        parser.error("Only complete training resumes")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.nproc < 1:
        parser.error("--nproc must be positive")
    if args.two_demo:
        if args.condition not in ("all", TWO_DEMO):
            parser.error(f"--two-demo trains only the condition {TWO_DEMO}")
        if args.input_ablation != "none":
            parser.error("--two-demo and --input-ablation are separate experiments")
        try:
            two_demo_spec(args.suite)
        except ValueError as error:
            parser.error(str(error))
    elif args.condition != "all" and args.condition not in MODELS:
        parser.error(f"Unknown condition {args.condition}" + (" (add --two-demo)" if args.condition == TWO_DEMO
                                                                else ""))
    for field in ("data", "optic", "models_root", "output"):
        setattr(args, field, getattr(args, field).resolve())
    verify_model_sources()
    passes = int(argument("--passes"))
    view = args.output / "training_view"
    if args.view_ready:
        receipt = json.loads((view / "data_receipt.json").read_text())
        expected = two_demo_spec(args.suite) if args.two_demo else read_recipe()["suites"][str(args.suite)]
        if (receipt["suite_id"], receipt["supports_sha256"], receipt.get("supports_per_pair", 1)) != \
                (args.suite, expected["supports_sha256"], 2 if args.two_demo else 1):
            raise ValueError(f"{view} was built for another suite, supports file or number of supports")
    elif not args.dry_run:
        build_training_view(args.suite, args.data, args.optic, view, passes, args.two_demo)
    # Each model trains on one GPU unless --nproc starts its own data-parallel group; a launcher's distributed
    # variables must not reach the trainer.
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")}
    environment.update(PYTHONPATH=os.pathsep.join([str(PACKAGE / "_training"), str(ICRT_SOURCE), *EXTRA_PYTHONPATH]),
                       CUBLAS_WORKSPACE_CONFIG=":4096:8")
    models = (TWO_DEMO,) if args.two_demo else MODELS if args.condition == "all" else (args.condition,)
    for condition in models:
        run = command(args, condition, view)
        if args.dry_run:
            print(shlex.join(run))
            continue
        if args.phase != "audit" and not args.resume and (args.output / condition).exists():
            raise FileExistsError(f"{args.output / condition} exists; use a fresh output or --resume")
        subprocess.run(run, cwd=ROOT, env=environment, check=True)
        if args.phase == "complete":
            final = args.output / condition / "pass_20.pt"
            receipt = {"recipe": read_recipe()["recipe"], "suite_id": args.suite, "condition": condition,
                       "checkpoint": str(final), "sha256": sha256_file(final)}
            (args.output / condition / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
