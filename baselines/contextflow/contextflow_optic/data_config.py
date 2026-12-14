"""ContextFlow data configuration for OPTIC suites.

Same transforms as the released ``ContextFlow`` LIBERO config (``CustomLeRobotLiberoIncontextInputs``,
``LiberoIncontextOutputs``, prompt tokenization, 224x224 resize, mean/std normalization with the demonstration
state/action aliases). OPTIC data has LIBERO's layout: ``image``, ``wrist_image`` (256x256, in the policy
orientation), ``state`` (8) and ``actions`` (7, OSC delta) at 10 Hz. What differs: the episodes are OPTIC's training
episodes, the support is the sample's training pair, and the prompt is the fixed sentence or the target's instruction.
"""
from __future__ import annotations

import dataclasses
import pathlib

import openpi.models.model as _model
import openpi.transforms as _transforms
from openpi.policies import libero_incontext_policy
from openpi.training import config as _config

from contextflow_optic import pairs as _pairs
from contextflow_optic import suites

TRAIN_KEYS = {
    "observation/image": "image",
    "observation/wrist_image": "wrist_image",
    "observation/state": "state",
    "actions": "actions",
    "prompt": "prompt",
    "episode_index": "episode_index",
    "frame_index": "frame_index",
    "index": "index",
    "task_index": "task_index",
    "dem_prompt_images": {"image": "dem_prompt_images/image", "wrist_image": "dem_prompt_images/wrist_image"},
    "dem_prompt_states": "dem_prompt_states",
    "dem_prompt_actions": "dem_prompt_actions",
    "selected_episode": "selected_episode",
}
# The policy server sends only what exists at test time: the current observation, the text and the support fields
# built by OpticPairedDataset.support_demo.
POLICY_KEYS = {
    "observation/image": "image",
    "observation/wrist_image": "wrist_image",
    "observation/state": "state",
    "prompt": "prompt",
    "dem_prompt_images": {"image": "dem_prompt_images/image", "wrist_image": "dem_prompt_images/wrist_image"},
    "dem_prompt_states": "dem_prompt_states",
    "dem_prompt_actions": "dem_prompt_actions",
    "selected_episode": "selected_episode",
}


@dataclasses.dataclass(frozen=True)
class OpticIncontextDataConfig(_config.DataConfigFactory):
    suite: int = 3
    model: str = "match"
    text: str = "fixed"
    data_dir: str = ""  # the suite's data directory, e.g. DATA/suite3
    sample_frames: int = 8
    sample_actions: int = 128
    norm_stats_aliases: dict[str, str] | None = dataclasses.field(
        default_factory=lambda: {"dem_prompt_all_states": "state", "dem_prompt_all_actions": "actions"}
    )

    def _groups(self, model_config: _model.BaseModelConfig, keys: dict) -> dict:
        return {
            "repack_transforms": _transforms.Group(inputs=[_transforms.RepackTransform(keys)]),
            "data_transforms": _transforms.Group(
                inputs=[libero_incontext_policy.CustomLeRobotLiberoIncontextInputs(
                    action_dim=model_config.action_dim, model_type=model_config.model_type)],
                outputs=[libero_incontext_policy.LiberoIncontextOutputs()],
            ),
            "model_transforms": _config.ModelTransformFactory()(model_config),
        }

    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            **self._groups(model_config, TRAIN_KEYS),
            prompt_from_task=False,
            local_files_only=True,
            train_episode=suites.train_episodes(self.data_root()),
        )

    def create_policy(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            **self._groups(model_config, POLICY_KEYS),
            prompt_from_task=False,
            local_files_only=True,
            train_episode=None,
        )

    def data_root(self) -> pathlib.Path:
        if not self.data_dir:
            raise ValueError("data_dir is not set")
        return pathlib.Path(self.data_dir)

    def build_dataset(self, model_config: _model.BaseModelConfig):
        from contextflow_optic.dataset import OpticPairedDataset

        root = self.data_root()
        return OpticPairedDataset(
            root,
            episodes=suites.train_episodes(root),
            pairs=_pairs.expand(_pairs.load(self.suite, self.model)),
            prompts=suites.texts(root, self.text),
            action_horizon=model_config.action_horizon,
            num_sample_frames=self.sample_frames,
            num_sample_actions=self.sample_actions,
        )


def install_dataset_hook() -> None:
    """Make ContextFlow's loader build OpticPairedDataset for OPTIC configs, unchanged otherwise.

    ``openpi.training.data_loader.create_custom_incontext_data_loader`` calls the module-level
    ``create_custom_dataset``; replacing that one name in the running process is the only hook needed, and no
    ContextFlow file is modified.
    """
    from openpi.training import data_loader

    if getattr(data_loader.create_custom_dataset, "_optic", False):
        return
    original = data_loader.create_custom_dataset

    def create_custom_dataset(data_config, model_config, data_config_factory=None):
        if isinstance(data_config_factory, OpticIncontextDataConfig):
            return data_config_factory.build_dataset(model_config)
        return original(data_config, model_config, data_config_factory)

    create_custom_dataset._optic = True
    data_loader.create_custom_dataset = create_custom_dataset
