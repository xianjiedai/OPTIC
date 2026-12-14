"""Check that the policy server feeds the model exactly what training fed it.

For sampled training frames, build the model input twice:
  training: OpticPairedDataset item -> ContextFlow's training transforms (repack, LIBERO in-context inputs,
            normalization, prompt tokenization, resize);
  server:   the same target frame sent as the runner sends it (PNG images, 8-D state), the support read by the
            server's SupportReader from its parquet, the model's text -> the transforms of ContextFlow's
            create_trained_policy_incontext.
Every array the model consumes must be bit-identical. No checkpoint or GPU is needed; the run directory must hold the
normalization statistics (contextflow_optic.train writes them first; --stats-only writes only them).

    python -m contextflow_optic.check --suite 3 --model location --data DATA/suite3 --run-dir runs/contextflow/s3_location
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np

from contextflow_optic import norm_stats as _norm_stats
from contextflow_optic import suites, train_config
from contextflow_optic.data_config import install_dataset_hook
from contextflow_optic.policy_server import SupportReader, build_observation, decode_png, policy_repack


def flatten(tree, prefix=""):
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from flatten(value, f"{prefix}{key}/")
    else:
        yield prefix.rstrip("/"), tree


def encode_png(image: np.ndarray) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def policy_input_transform(config, norm_stats):
    """The input transforms the server's policy applies, in create_trained_policy_incontext's order."""
    from openpi import transforms

    data_config = config.data.create_policy(config.assets_dirs, config.model)
    return transforms.compose([
        *policy_repack(config).inputs,
        transforms.InjectDefaultPrompt(None),
        *data_config.data_transforms.inputs,
        transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm,
                             norm_stats_aliases=getattr(config.data, "norm_stats_aliases", None),
                             norm_stats_alias_pad_dims=getattr(config.data, "norm_stats_alias_pad_dims", None)),
        *data_config.model_transforms.inputs,
    ])


def run(args) -> dict:
    from openpi.training import data_loader

    text = args.text or suites.DEFAULT_TEXT[args.model]
    config = train_config.make(suite=args.suite, model=args.model, text=text, data_dir=args.data,
                               run_dir=args.run_dir, exp_name="check", num_workers=0)
    install_dataset_hook()
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.norm_stats is None:
        raise SystemExit(f"no normalization statistics under {train_config.norm_stats_dir(config)}; "
                         "run contextflow_optic.train --stats-only first")
    dataset = config.data.build_dataset(config.model)
    training = data_loader.transform_dataset(  # as data_loader.create_custom_incontext_data_loader calls it
        dataset, data_config, norm_stats_aliases=config.data.norm_stats_aliases,
        norm_stats_alias_pad_dims=getattr(config.data, "norm_stats_alias_pad_dims", None))
    policy_inputs = policy_input_transform(config, data_config.norm_stats)
    reader = SupportReader(config.data.sample_frames, config.data.sample_actions, config.model.action_horizon)
    texts = suites.texts(args.data, text)
    root = Path(args.data).resolve()

    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(dataset), size=min(args.samples, len(dataset)), replace=False)
    report = {"suite": args.suite, "model": args.model, "text": text, "samples": 0, "mismatches": [],
              "compared_keys": None}
    for index in map(int, indices):
        target, row, support = dataset.sample_key(index)
        expected = dict(flatten(training[index]))

        raw = dataset._hf_dataset_raw[row]
        image = decode_png(encode_png(np.asarray(raw["image"])))  # as the runner sends it
        wrist = decode_png(encode_png(np.asarray(raw["wrist_image"])))
        located_root, episode = reader.locate(str(_norm_stats.episode_parquet(root, support)))
        demo = reader.demo(located_root, episode)
        observation = build_observation(image, wrist, np.asarray(raw["state"]), texts[target], demo)
        actual = dict(flatten(policy_inputs(observation)))

        keys = sorted(k for k in actual if k in expected)
        report["compared_keys"] = report["compared_keys"] or keys
        missing = sorted(set(actual) - set(expected))
        if missing:
            report["mismatches"].append({"index": index, "only_in_server": missing})
        for key in keys:
            a, b = np.asarray(expected[key]), np.asarray(actual[key])
            if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):
                report["mismatches"].append({
                    "index": index, "target": target, "support": support, "key": key,
                    "train": [list(a.shape), str(a.dtype)], "server": [list(b.shape), str(b.dtype)],
                    "max_abs_diff": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                    if a.shape == b.shape else None,
                })
        report["samples"] += 1
    report["ok"] = not report["mismatches"]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=int, required=True, choices=suites.SUITES)
    parser.add_argument("--model", required=True, choices=suites.MODELS)
    parser.add_argument("--text", choices=suites.TEXTS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="the training run directory (its statistics)")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    report = run(args)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
