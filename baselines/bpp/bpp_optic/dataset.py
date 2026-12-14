"""BPP dataset over an OPTIC replay buffer whose prompts follow the benchmark's training pairs instead of BPP's own
pairing.

BPP (LIBERO) pairs each receding-horizon sample with a random demonstration of the same task and, for speed,
shares one prompt across a whole batch of one task. OPTIC instead names, for every Train target, the supports it
may be prompted with. Here pass p (= epoch) prompts target t with supports[t][p % K], the benchmark's pairing
rule, and a training batch holds `prompts_per_batch` targets: each contributes `batch_size / prompts_per_batch`
of its own timesteps and is encoded against its own support (the prompt encoder repeats each encoded prompt over
its block: third_party/behavior_prompting, prompt_obs_encoder.py). Everything else (sampling horizons, prompt chunking,
normalization, collation) is BPP's code, unchanged.

The unified model (condition "unified") trains on the object-follow and location-follow pairs of every target
together: each pass holds both pairs of every target, and each prompt carries its pair's mode id (object/match 0,
location 1) in prompt["metadata"]["mode_id"] for bpp_optic.mode_encoder.

The two-demonstration model (condition "two_demo", supports_per_prompt = 2, pairs from bpp_optic.build_two_demo_pairs)
lists two supports per bank entry; the prompt of a block is their prompts concatenated in time, as
bpp_optic.policy_server builds it when a case sends two supports. It has no mode input (mode id 0, unused).

zero_state / zero_image = "all" (input ablations) zero the raw low-dimensional inputs / black the images of both the
support prompt and the receding observations; the normalizer is still fitted on the real data.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate

from behavior_prompting.common.pytorch_util import dict_apply
from behavior_prompting.common.replay_buffer import ReplayBuffer
from behavior_prompting.train_network.common.sampler import (
    SequenceSampler, get_train_mask, get_training_split_info_from_train_mask)
from behavior_prompting.train_network.dataset.base_dataset import BaseDataset
from behavior_prompting.train_network.model.common.normalize_util import (
    array_to_stats, get_identity_normalizer_from_stat, get_image_identity_normalizer,
    get_range_normalizer_from_stat, robomimic_abs_action_only_normalizer_from_stat)
from behavior_prompting.train_network.model.common.normalizer import Normalizer
from behavior_prompting.train_network.utils.prompt_util import collate_prompts

from bpp_optic.common import CAMERAS, LOWDIM_KEYS, ablates, images_to_float_chw, zero_lowdim, zero_rgb

RGB_KEYS = tuple(key for key, _ in CAMERAS)
MODES = {"match": 0, "object": 0, "location": 1, "two_demo": 0}  # benchmark mode tokens; two_demo has no mode
UNIFIED = ("object", "location")


def load_replay_buffer(zarr_path: str) -> ReplayBuffer:
    """Metadata and low-dimensional data in memory, images left on disk (read per sample)."""
    import zarr
    group = zarr.open(str(zarr_path), mode="r")
    root = {"data": {}, "meta": {key: group["meta"][key][:] for key in group["meta"].array_keys()}, "labels": {}}
    for key in group["data"].array_keys():
        root["data"][key] = group["data"][key] if key in RGB_KEYS else group["data"][key][:]
    return ReplayBuffer(root=root)


class ExplicitPairSampler(SequenceSampler):
    """BPP's pair-prompting sampler; the prompt of each sample is its target's support for the current pass."""

    def __init__(self, *, supports: Dict[int, list], pass_index: int = 0, **kwargs):
        self.supports = supports
        self.pass_index = pass_index
        super().__init__(seed=pass_index, **kwargs)

    def setup_indices(self, seed: int = 0):
        self.pass_index = int(seed)
        super().setup_indices(seed)

    def setup_indices_with_pair_prompting(self, seed: int):
        if self.only_prompt:
            valid = np.where(self.mask)[0]
            self.indices = np.arange(len(valid))
            self.prompt_indices = valid
            return
        self.setup_indices_without_prompting()
        if len(self.indices):
            # Only targets with training pairs are trained on (all Train episodes of a full conversion; a smoke
            # subset keeps the targets whose supports it contains). Supports stay loadable as prompts.
            self.indices = self.indices[np.isin(self.indices[:, 2], list(self.supports))]
        tasks = self.indices[:, 2] if len(self.indices) else np.zeros(0, dtype=int)
        self.prompt_indices = np.array(
            [self.supports[int(t)][self.pass_index % len(self.supports[int(t)])] for t in tasks], dtype=int)

    def support_of(self, task_idx: int) -> int:
        bank = self.supports[int(task_idx)]
        return int(bank[self.pass_index % len(bank)])


class OpticPairDataset(BaseDataset):
    def __init__(self,
                 shape_meta: dict,
                 zarr_path: str,
                 pairs_path: str,
                 condition: str,
                 dataset_path: Optional[str] = None,
                 replay_buffer: Optional[ReplayBuffer] = None,
                 training_split_info: Optional[Dict[str, bool]] = None,
                 only_prompt: bool = False,
                 action_padding: bool = True,
                 val_ratio: float = 0.0,
                 prompts_per_batch: int = 4,
                 supports_per_prompt: int = 1,
                 seed: int = 0,
                 zero_state: str = "none",
                 zero_image: str = "none",
                 **unused):
        del dataset_path, unused  # BPP's workspace passes these; the paths above locate the data
        if replay_buffer is None:
            replay_buffer = load_replay_buffer(zarr_path)
        pairs = json.loads(Path(pairs_path).read_text())
        rules = UNIFIED if condition == "unified" else (condition,)
        for rule in rules:
            if rule not in pairs["conditions"]:
                raise ValueError(f"Unknown condition {rule}; {pairs_path} has {sorted(pairs['conditions'])}")
        self.supports_per_prompt = int(supports_per_prompt)

        def entry(support):
            if self.supports_per_prompt == 1:
                return int(support)
            if len(support) != self.supports_per_prompt:
                raise ValueError(f"Expected {self.supports_per_prompt} supports per prompt, found {support}")
            return tuple(int(s) for s in support)

        # rule -> target -> supports; a single-rule model has one rule, the unified model two
        self.banks = {rule: {int(t): [entry(s) for s in bank] for t, bank in pairs["conditions"][rule].items()}
                      for rule in rules}
        self.supports = {t: [s for bank in self.banks.values() for e in bank.get(t, [])
                             for s in (e if isinstance(e, tuple) else (e,))]
                         for t in sorted(set().union(*self.banks.values()))}
        assert replay_buffer.n_episodes == replay_buffer.n_tasks, "one task per episode"

        train_mask = get_train_mask(replay_buffer, "task", val_ratio, training_split_info, seed)
        # Training seed of the batch grouping (ExplicitPairBatchedDataset); set task.dataset.seed together with
        # training.seed (scripts/train.sh SEED). Seed 0 groups the batches with default_rng(10_000 + pass).
        self.seed = int(seed)
        self.shape_meta = shape_meta
        self.replay_buffer = replay_buffer
        self.train_mask = train_mask
        self.only_prompt = only_prompt
        self.condition = condition
        self.prompts_per_batch = int(prompts_per_batch)
        self.lowdim_keys = list(LOWDIM_KEYS)
        # Input ablations, applied after loading; get_normalizer reads the replay buffer, never these zeros.
        self.zero_state, self.zero_image = ablates(zero_state), ablates(zero_image)
        self.sampler_kwargs = dict(shape_meta=shape_meta, replay_buffer=replay_buffer, action_padding=action_padding,
                                   sample_type="task", only_prompt=only_prompt, supports=self.supports,
                                   action_key="action")
        self.sampler = ExplicitPairSampler(mask=train_mask, **self.sampler_kwargs)

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = ExplicitPairSampler(mask=~self.train_mask, **self.sampler_kwargs)
        return val_set

    def get_normalizer(self, **kwargs) -> Normalizer:
        """BPP's LIBERO normalizer, computed on the replay buffer (identical keys and rules)."""
        normalizer = Normalizer()
        normalizer["action"] = robomimic_abs_action_only_normalizer_from_stat(
            array_to_stats(self.replay_buffer["action"]))
        normalizer["ee_pos"] = get_range_normalizer_from_stat(array_to_stats(self.replay_buffer["ee_pos"]))
        normalizer["ee_ori"] = get_identity_normalizer_from_stat(array_to_stats(self.replay_buffer["ee_ori"]))
        normalizer["gripper_states"] = get_range_normalizer_from_stat(
            array_to_stats(self.replay_buffer["gripper_states"]))
        for key in RGB_KEYS:
            normalizer[key] = get_image_identity_normalizer()
        prompt_normalizer = copy.deepcopy(normalizer)
        prompt_normalizer.set_prompt_normalizer(None)
        normalizer.set_prompt_normalizer(prompt_normalizer)
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer["action"])

    def __len__(self):
        return len(self.sampler)

    @staticmethod
    def _prepare(obs: dict) -> None:
        for key in RGB_KEYS:
            if key in obs:
                obs[key] = images_to_float_chw(obs[key])
        for key in LOWDIM_KEYS:
            if key in obs:
                obs[key] = obs[key].astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        data = self.sampler.sample_sequence(idx)
        self._prepare(data)
        if "prompt" in data:
            self._prepare(data["prompt"]["obs"])
        for obs in (data, data["prompt"]["obs"]) if "prompt" in data else (data,):
            if self.zero_state:
                zero_lowdim(obs)
            if self.zero_image:
                zero_rgb(obs)
        action = data.pop("action", None)
        metadata = data.pop("metadata", {})
        result = {"obs": dict_apply(data, torch.from_numpy), "metadata": metadata}
        if action is not None:
            result["action"] = torch.from_numpy(action.astype(np.float32))
        return result

    def shuffle_data_ordering(self, seed: int):
        self.sampler.shuffle_data_ordering(seed)  # seed = epoch = pass index

    def requires_epoch_shuffle(self) -> bool:
        return True  # every pass changes the support of each target

    def is_multi_task(self) -> bool:
        return True

    def get_unique_task_name_to_dataset_indices(self) -> Dict[str, list]:
        return self.sampler.get_unique_task_name_to_dataset_indices()

    def get_training_split_info(self) -> Dict[str, bool]:
        return get_training_split_info_from_train_mask(self.replay_buffer, "task", self.train_mask)

    def set_ignore_prompt(self, ignore_prompt: bool):
        self.sampler.set_ignore_prompt(ignore_prompt)

    def get_ignore_prompt(self) -> bool:
        return self.sampler.get_ignore_prompt()


class ExplicitPairBatchedDataset(Dataset):
    """Drop-in for BPP's BatchedByTaskDataset: item b is one whole training batch of `prompts_per_batch` blocks.

    A pass covers every timestep of every target once per rule (once for a single-rule model, twice for the unified
    model): each target's timesteps are shuffled and cut into blocks of batch_size / prompts_per_batch (the last
    block is topped up with repeats of that target), the blocks of all targets are shuffled together and grouped.
    Each block carries its target's support for the pass and the rule's mode id. The batch count depends only on
    episode lengths, so the LR schedule fixed at epoch 0 holds for every pass.
    """

    def __init__(self, dataset: OpticPairDataset, dataloader_config: dict, shape_meta: dict, balanced: bool,
                 prompt_dataset: Optional[OpticPairDataset] = None):
        del shape_meta, balanced
        if prompt_dataset is None:
            raise ValueError("Explicit training pairs need BPP's separate prompt dataset (pair prompting, grouped)")
        batch_size, per_batch = int(dataloader_config["batch_size"]), dataset.prompts_per_batch
        if per_batch < 1 or batch_size % per_batch:
            raise ValueError(f"batch_size {batch_size} must be a multiple of prompts_per_batch {per_batch}")
        self.dataset, self.prompt_dataset = dataset, prompt_dataset
        # The prompt dataset lists every Train task once; map a support's task index to its item.
        self.prompt_item = {int(task): item for item, task in enumerate(prompt_dataset.sampler.prompt_indices)}
        self.block = batch_size // per_batch
        sampler = dataset.sampler
        # Seed 0 draws default_rng(10_000 + pass); another seed draws its own block contents and block order for every
        # pass. training.seed alone would change initialization, augmentation and the order in which these batches
        # are visited, but not which timesteps and targets share a batch.
        seed = int(getattr(dataset, "seed", 0))
        rng = np.random.default_rng(10_000 + sampler.pass_index if seed == 0 else [seed, 10_000 + sampler.pass_index])
        blocks = []
        for name, indices in sorted(dataset.get_unique_task_name_to_dataset_indices().items()):
            indices = np.asarray(indices)
            task = int(sampler.indices[indices[0], 2])
            for rule, bank in dataset.banks.items():
                if task not in bank:
                    continue
                support = bank[task][sampler.pass_index % len(bank[task])]
                rng.shuffle(indices)
                for start in range(0, len(indices), self.block):
                    part = indices[start:start + self.block]
                    if len(part) < self.block:
                        part = np.concatenate([part, rng.choice(indices, self.block - len(part))])
                    blocks.append((task, support, MODES[rule], part))
        order = rng.permutation(len(blocks))
        blocks = [blocks[i] for i in order]
        self.batches = [blocks[i * per_batch:(i + 1) * per_batch] for i in range(len(blocks) // per_batch)]
        self.pass_index = sampler.pass_index

    def __len__(self):
        return len(self.batches)

    def prompt_for(self, support) -> dict:
        """The prompt of one support, or of several concatenated in time (policy_server.concat_prompts)."""
        if isinstance(support, int):
            return self.prompt_dataset[self.prompt_item[support]]["obs"]["prompt"]
        lengths = self.prompt_dataset.replay_buffer.task_lengths
        frames = sum(int(lengths[s]) for s in support)
        limit = int(self.dataset.shape_meta["max_sequence_length"])
        if frames > limit:
            raise ValueError(f"Supports {support} have {frames} frames, the prompt embedding holds {limit}")
        parts = [self.prompt_dataset[self.prompt_item[s]]["obs"]["prompt"] for s in support]
        return {**parts[0], "action": torch.cat([p["action"] for p in parts]),
                "obs": {k: torch.cat([p["obs"][k] for p in parts]) for k in parts[0]["obs"]}}

    def __getitem__(self, idx):
        assert self.dataset.get_ignore_prompt(), "receding samples must be loaded without their own prompt"
        blocks = self.batches[idx]
        batch = default_collate([self.dataset[int(i)] for _, _, _, part in blocks for i in part])
        prompts = [{"obs": {"prompt": self.prompt_for(support)}} for _, support, _, _ in blocks]
        batch["obs"]["prompt"] = collate_prompts(prompts)["obs"]["prompt"]
        # read only by bpp_optic.mode_encoder (unified model); BPP's own encoder ignores it
        batch["obs"]["prompt"]["metadata"]["mode_id"] = torch.tensor([mode for _, _, mode, _ in blocks])
        batch["metadata"]["task_name"] = "optic_explicit_pairs"
        batch["metadata"]["prompt_task_idx"] = torch.tensor([support if isinstance(support, int) else support[0]
                                                         for _, support, _, _ in blocks])
        return batch
