"""OPTIC training samples for ContextFlow's data pipeline.

``OpticPairedDataset`` subclasses ContextFlow's ``CustomLeRobotDataset`` and changes only which support episode is
used: the sample's pair from the training pairs instead of a random episode of the same task. Reading the target
frame, its 50-step action chunk and the support's 8 frames plus 128 state/action steps is the parent's code, so
training and the policy server (which calls ``support_demo``) sample a support identically.

Each sample also carries ``prompt``: the fixed sentence or the target episode's instruction.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from openpi.training.custom_dataset import CustomLeRobotDataset


def lerobot_fps(root: Path) -> int:
    return int(json.loads((Path(root) / "meta/info.json").read_text())["fps"])


class OpticPairedDataset(CustomLeRobotDataset):
    def __init__(
        self,
        root: str | Path,
        *,
        episodes: list[int] | None,
        pairs: list[tuple[int, int]] = (),
        prompts: dict[int, str] | None = None,
        action_horizon: int = 50,
        num_sample_frames: int = 8,
        num_sample_actions: int = 128,
    ):
        root = Path(root)
        fps = lerobot_fps(root)
        super().__init__(
            repo_id=f"local/{root.parent.name}_{root.name}"[:96],  # a label; data is read from root
            root=root,
            episodes=episodes,
            delta_timestamps={"actions": [t / fps for t in range(action_horizon)]},
            local_files_only=True,
            num_sample_frames=num_sample_frames,
            num_sample_actions=num_sample_actions,
            random_select=True,
        )
        self._prompts = dict(prompts or {})
        self._forced_support: int | None = None
        rows, supports, targets = [], [], []
        for target, support in pairs:
            position = self._position(target)
            self._position(support)  # supports must be loaded too
            start, end = int(self._ep_starts_np[position]), int(self._ep_ends_np[position])
            rows.append(np.arange(start, end, dtype=np.int64))
            supports.append(np.full(end - start, support, dtype=np.int64))
            targets.append(np.full(end - start, target, dtype=np.int64))
            if target not in self._prompts:
                raise KeyError(f"no text for target episode {target}")
        empty = np.zeros(0, dtype=np.int64)
        self._rows = np.concatenate(rows) if rows else empty
        self._supports = np.concatenate(supports) if supports else empty
        self._targets = np.concatenate(targets) if targets else empty

    def _position(self, episode: int) -> int:
        if self._episode_id_to_idx is None:
            return int(episode)
        if episode not in self._episode_id_to_idx:
            raise KeyError(f"episode {episode} is not loaded from {self.root}")
        return self._episode_id_to_idx[episode]

    def __len__(self) -> int:
        return len(self._rows)

    def sample_key(self, index: int) -> tuple[int, int, int]:
        """(target episode, frame row in the loaded table, support episode) of a sample."""
        return int(self._targets[index]), int(self._rows[index]), int(self._supports[index])

    def __getitem__(self, index) -> dict:
        target, row, support = self.sample_key(int(index))
        self._forced_support = support
        try:
            item = super().__getitem__(row)
        finally:
            self._forced_support = None
        if int(item["episode_index"]) != target:
            raise RuntimeError(f"row {row} belongs to episode {int(item['episode_index'])}, expected {target}")
        if int(item["selected_episode"][0]) != support:
            raise RuntimeError(f"support {int(item['selected_episode'][0])} was used instead of {support}")
        item["prompt"] = self._prompts[target]
        return item

    def select_incontext_episode(self, other_episodes, **kwargs) -> int:
        if self._forced_support is None:
            raise RuntimeError("OpticPairedDataset selects supports only through its training pairs")
        return self._forced_support

    def support_demo(self, episode: int) -> dict:
        """The support fields of ``episode`` exactly as training builds them."""
        self._position(episode)
        self._forced_support = int(episode)
        try:
            task_index = next(iter(self.task_to_episode))
            return self.load_incontext_demonstration(current_ep_idx=-1, task_index=task_index)
        finally:
            self._forced_support = None
