"""BPP's prompt encoder with a learned mode embedding, for the unified model.

The benchmark's unified models train on the object-follow and location-follow pairs of every target together and
tell the two rules apart by a mode token (object/match 0, location 1). BPP has no such input; here a learned
embedding of the pair's mode is added to the receding-observation queries of BPP's prompt-with-obs decoder (`tgt`,
next to their position embedding), the queries that cross-attend the support.
Everything else is PairPromptObsEncoder at 96294c3, unchanged: the embedding enters through a forward pre-hook on
the decoder, so the encoder's own forward and state-dict keys stay BPP's.

The mode travels with the prompt: prompt["metadata"]["mode_id"] holds one id per prompt (training batches carry
one prompt per block of receding samples, see third_party/behavior_prompting); `prompt()` caches it with the
encoded support for inference.
"""
from __future__ import annotations

import torch
from torch import nn

from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import PairPromptObsEncoder


class ModePairPromptObsEncoder(PairPromptObsEncoder):
    def __init__(self, *args, num_modes: int = 2, n_emb: int = 768, **kwargs):
        super().__init__(*args, n_emb=n_emb, **kwargs)
        if not self.prompt_with_obs_decoder_enabled:
            raise ValueError("the mode embedding is added to the prompt-with-obs decoder queries")
        self.num_modes = int(num_modes)
        self.mode_emb = nn.Parameter(torch.zeros(self.num_modes, n_emb))
        nn.init.normal_(self.mode_emb, mean=0.0, std=0.02)
        self.mode_cache = None
        self._mode = None
        self._example = False
        self.prompt_with_obs_decoder.register_forward_pre_hook(self._add_mode, with_kwargs=True)

    def _add_mode(self, module, args, kwargs):
        mode = self._mode
        if mode is None:
            if not self._example:
                raise ValueError("unified BPP needs prompt['metadata']['mode_id'] (object/match 0, location 1)")
            mode = torch.zeros(1, dtype=torch.long)
        tgt = kwargs["tgt"]
        embedding = self.mode_emb[torch.as_tensor(mode, device=tgt.device).long().view(-1)]
        if embedding.shape[0] != tgt.shape[0]:
            if tgt.shape[0] % embedding.shape[0]:
                raise ValueError(f"{embedding.shape[0]} mode ids for a batch of {tgt.shape[0]}")
            embedding = embedding.repeat_interleave(tgt.shape[0] // embedding.shape[0], dim=0)
        kwargs["tgt"] = tgt + embedding[:, None, :].to(tgt.dtype)
        return args, kwargs

    def forward(self, obs_dict, *args, **kwargs):
        prompt = obs_dict.get("prompt")
        self._mode = prompt.get("metadata", {}).get("mode_id") if prompt is not None else self.mode_cache
        try:
            return super().forward(obs_dict, *args, **kwargs)
        finally:
            self._mode = None

    def prompt(self, prompt_dict: dict):
        mode = prompt_dict.get("metadata", {}).get("mode_id")
        if mode is None:
            raise ValueError("unified BPP needs prompt['metadata']['mode_id'] (object/match 0, location 1)")
        super().prompt(prompt_dict)
        self.mode_cache = mode

    def reset(self) -> None:
        super().reset()
        self.mode_cache = None

    def get_optim_groups(self, lr: float, weight_decay: float):
        # like BPP's position embeddings, the mode embedding has no weight decay
        return [*super().get_optim_groups(lr=lr, weight_decay=weight_decay),
                {"params": [self.mode_emb], "weight_decay": 0.0, "lr": lr}]

    @torch.inference_mode()
    def output_shape(self):
        self._example = True  # BPP's shape probe builds a prompt without metadata
        try:
            return super().output_shape()
        finally:
            self._example = False
