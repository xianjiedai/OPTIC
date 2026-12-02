"""Consistency checks of a converted suite before training (CPU only, no model weights).

  1. the action and rotation mapping round-trips (BPP 10-D -> OPTIC 7-D)
  2. the prompt the trainer builds for a Train episode equals the one the policy server builds from its parquet
  3. a receding observation of the trainer equals the server's encoding of the same recorded frame
  4. a training batch holds prompts_per_batch blocks, each prompted with its target's support for the pass
  5. (--supports-per-prompt > 1) a training prompt equals the server's concatenation of its supports' prompts
  6. (--zero-state all / --zero-image all) every ablated stream is all 0 and every other stream equals the plain one
     bit for bit (trainer samples, prompts, a whole batch, the server's prompt and observation); the normalizer equals
     the plain one

Usage: python -m bpp_optic.check --converted DIR --data DATA --condition {match,object,location,unified,two_demo}
           [--episodes 3] [--supports-per-prompt 1] [--zero-state {none,all}] [--zero-image {none,all}]
"""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np


def shape_meta():
    from omegaconf import OmegaConf
    task = OmegaConf.load(Path(__file__).resolve().parent / "config/task/optic_defaults.yaml")
    task.data_root = "unused"
    return OmegaConf.to_container(OmegaConf.create({"task": task, "shape_meta": "${task.shape_meta}"}),
                                  resolve=True)["shape_meta"]


def same_or_zero(ablated, plain, zero_state: bool, zero_image: bool, where: str) -> None:
    """Low-dim keys all 0 when the state is ablated, images all 0 when they are, everything else bit-identical."""
    from bpp_optic.common import CAMERAS, LOWDIM_KEYS
    rgb = {key for key, _ in CAMERAS}
    seen = set()
    for key, value in plain.items():
        if not hasattr(value, "shape"):
            continue
        a, b = np.asarray(ablated[key]), np.asarray(value)
        assert a.shape == b.shape and a.dtype == b.dtype, (where, key)
        if (zero_state and key in LOWDIM_KEYS) or (zero_image and key in rgb):
            assert not a.any(), (where, key, "not all zero")
            assert b.any(), (where, key, "the real stream is already all zero")
        else:
            assert a.tobytes() == b.tobytes(), (where, key, "differs from the plain stream")
        seen.add(key)
    assert set(LOWDIM_KEYS) | rgb <= seen, (where, seen)


def check_ablation(args, kwargs, meta, chunker, sources, source_index, observation, session, dataset, prompts) -> None:
    import torch
    from bpp_optic.common import LOWDIM_KEYS, ablates
    from bpp_optic.dataset import ExplicitPairBatchedDataset, OpticPairDataset
    from bpp_optic.policy_server import BppSession, prompt_from_parquet
    zero_state, zero_image = ablates(args.zero_state), ablates(args.zero_image)
    assert {k for k, v in meta["obs"].items() if v["type"] == "low_dim"} == set(LOWDIM_KEYS)
    plain = dict(kwargs, zero_state="none", zero_image="none")
    plain_prompts, plain_dataset = OpticPairDataset(only_prompt=True, **plain), OpticPairDataset(**plain)
    plain_dataset.set_ignore_prompt(True)
    a, b = dataset.get_normalizer().state_dict(), plain_dataset.get_normalizer().state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), "normalizer differs from the plain one"
    print(f"6. normalizer equals the plain one on all {len(a)} tensors")
    for index in (0, 5, 500):
        x, y = dataset[index], plain_dataset[index]
        same_or_zero(x["obs"], y["obs"], zero_state, zero_image, f"sample {index}")
        assert torch.equal(x["action"], y["action"]), "target action changed"
    for task in range(min(args.episodes, len(source_index))):
        x, y = prompts[task]["obs"]["prompt"], plain_prompts[task]["obs"]["prompt"]
        same_or_zero(x["obs"], y["obs"], zero_state, zero_image, f"prompt {task}")
        assert torch.equal(x["action"], y["action"]), "prompt action changed"
        served, _ = prompt_from_parquet(sources[int(source_index[task])], meta, chunker, zero_state=args.zero_state,
                                        zero_image=args.zero_image)
        unserved, _ = prompt_from_parquet(sources[int(source_index[task])], meta, chunker)
        same_or_zero(served["obs"], unserved["obs"], zero_state, zero_image, f"server prompt {task}")
        assert np.array_equal(served["action"], unserved["action"]), "server prompt action changed"
    other = BppSession.__new__(BppSession)
    other.lowdim_keys, other.rgb_keys, other.image_convention = session.lowdim_keys, session.rgb_keys, "optic"
    other.zero_state, other.zero_image = "none", "none"
    same_or_zero(session._observation(observation), other._observation(observation), zero_state, zero_image,
                 "server observation")
    for d, p in ((dataset, prompts), (plain_dataset, plain_prompts)):
        d.shuffle_data_ordering(0)
        p.shuffle_data_ordering(0)
    x = ExplicitPairBatchedDataset(dataset, {"batch_size": 100}, meta, True, prompts)[0]
    y = ExplicitPairBatchedDataset(plain_dataset, {"batch_size": 100}, meta, True, plain_prompts)[0]
    same_or_zero(x["obs"], y["obs"], zero_state, zero_image, "batch")
    same_or_zero(x["obs"]["prompt"]["obs"], y["obs"]["prompt"]["obs"], zero_state, zero_image, "batch prompt")
    assert torch.equal(x["action"], y["action"]), "target action changed"
    assert torch.equal(x["obs"]["prompt"]["action"], y["obs"]["prompt"]["action"]), "prompt action changed"
    print(f"6. zero_state={args.zero_state} zero_image={args.zero_image}: ablated streams all 0, the others identical "
          "to the plain ones (samples, prompts, server prompt and observation, batch)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="the OPTIC data root (contains suiteN/)")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--supports-per-prompt", type=int, default=1)
    parser.add_argument("--zero-state", default="none", choices=("none", "all"))
    parser.add_argument("--zero-image", default="none", choices=("none", "all"))
    args = parser.parse_args()
    from PIL import Image
    from behavior_prompting.train_network.utils.prompt_util import PromptActionChunker
    from bpp_optic.common import action_from_bpp, action_to_bpp, decode_image
    from bpp_optic.convert import train_episodes
    from bpp_optic.dataset import MODES, ExplicitPairBatchedDataset, OpticPairDataset
    from bpp_optic.policy_server import BppSession, concat_prompts, prompt_from_parquet

    rng = np.random.default_rng(0)
    actions = np.concatenate([rng.uniform(-1, 1, (1000, 6)), rng.choice([-1.0, 1.0], (1000, 1))], 1)
    error = np.abs(action_from_bpp(action_to_bpp(actions)) - actions).max()
    print(f"1. action round trip max error {error:.2e}")
    assert error < 1e-5

    meta = shape_meta()
    receipt = json.loads((args.converted / "receipt.json").read_text())
    suite = receipt["suite"]
    kwargs = dict(shape_meta=meta, zarr_path=str(args.converted / "replay.zarr"),
                  pairs_path=str(args.converted / "pairs.json"), condition=args.condition,
                  supports_per_prompt=args.supports_per_prompt, zero_state=args.zero_state,
                  zero_image=args.zero_image)
    prompts = OpticPairDataset(only_prompt=True, **kwargs)
    chunker = PromptActionChunker(meta)
    sources = dict(train_episodes(suite, args.data))
    source_index = prompts.replay_buffer.meta["source_episode_index"]
    for task in range(min(args.episodes, len(source_index))):
        mine = prompts[task]["obs"]["prompt"]
        theirs, frames = prompt_from_parquet(sources[int(source_index[task])], meta, chunker,
                                             zero_state=args.zero_state, zero_image=args.zero_image)
        assert frames == int(prompts.replay_buffer.task_lengths[task])
        assert mine["action"].shape == theirs["action"].shape[1:], (mine["action"].shape, theirs["action"].shape)
        assert np.array_equal(mine["action"].numpy(), theirs["action"][0])
        for key, value in theirs["obs"].items():
            assert np.array_equal(mine["obs"][key].numpy(), value[0]), key
        print(f"2. task {task}: trainer and server prompts identical ({mine['action'].shape[0]} prompt steps, "
              f"{frames} frames)")

    dataset = OpticPairDataset(**kwargs)
    dataset.set_ignore_prompt(True)
    sample = dataset[5]
    task, within = int(sample["metadata"]["task_idx"]), int(dataset.sampler.indices[5][0])
    import pyarrow.parquet as pq
    row = pq.read_table(sources[int(source_index[task])]).slice(within, 1).to_pylist()[0]
    observation = {"state": row["state"], "images_png_base64": {}}
    for key in ("image", "wrist_image"):
        stream = BytesIO()
        Image.fromarray(decode_image(row[key])).save(stream, format="PNG")
        observation["images_png_base64"][key] = base64.b64encode(stream.getvalue()).decode()
    session = BppSession.__new__(BppSession)
    session.lowdim_keys, session.rgb_keys = ["ee_pos", "ee_ori", "gripper_states"], ["agentview_rgb",
                                                                                    "eye_in_hand_rgb"]
    session.image_convention = "optic"
    session.zero_state, session.zero_image = args.zero_state, args.zero_image
    served = session._observation(observation)
    for key, value in served.items():
        assert np.allclose(sample["obs"][key][-1].numpy(), value, atol=1e-6), key
    print(f"3. receding observation of task {task} step {within}: trainer and server identical")

    for pass_index in (0, 1):
        dataset.shuffle_data_ordering(pass_index)
        prompts.shuffle_data_ordering(pass_index)
        batched = ExplicitPairBatchedDataset(dataset, {"batch_size": 100}, meta, True, prompts)
        batch = batched[0]
        blocks = batched.batches[0]
        for target, support, mode, part in blocks:
            assert any(target in bank and bank[target][pass_index % len(bank[target])] == support
                       and MODES[rule] == mode for rule, bank in dataset.banks.items()), (target, support, mode)
            assert all(int(dataset.sampler.indices[i][2]) == target for i in part)
        assert batch["obs"]["prompt"]["metadata"]["mode_id"].tolist() == [m for _, _, m, _ in blocks]
        print(f"4. pass {pass_index}: {len(batched)} batches; batch 0 targets/supports/modes "
              f"{[(t, s, m) for t, s, m, _ in blocks]}, action {tuple(batch['action'].shape)}, "
              f"prompt action {tuple(batch['obs']['prompt']['action'].shape)}, "
              f"agentview {tuple(batch['obs']['agentview_rgb'].shape)}")
    if args.supports_per_prompt > 1:
        mask = batch["obs"]["prompt"]["metadata"]["mask"]
        for b, (target, support, _, _) in enumerate(blocks):
            assert isinstance(support, tuple) and len(support) == args.supports_per_prompt, support
            theirs = [prompt_from_parquet(sources[int(source_index[s])], meta, chunker, zero_state=args.zero_state,
                                          zero_image=args.zero_image) for s in support]
            joined = concat_prompts([p for p, _ in theirs])
            mine = batched.prompt_for(support)
            steps = joined["action"].shape[1]
            assert np.array_equal(mine["action"].numpy(), joined["action"][0])
            assert np.array_equal(batch["obs"]["prompt"]["action"][b, :steps].numpy(), joined["action"][0])
            assert not mask[b, :steps].any() and mask[b, steps:].all(), (b, steps)
            for key, value in joined["obs"].items():
                assert np.array_equal(mine["obs"][key].numpy(), value[0]), key
                assert np.array_equal(batch["obs"]["prompt"]["obs"][key][b, :steps].numpy(), value[0]), key
            print(f"5. target {target} supports {support}: trainer prompt equals the server's concatenation "
                  f"({steps} prompt steps, {sum(f for _, f in theirs)} frames)")
    if args.zero_state != "none" or args.zero_image != "none":
        check_ablation(args, kwargs, meta, chunker, sources, source_index, observation, session, dataset, prompts)
    print("all checks passed")


if __name__ == "__main__":
    main()
