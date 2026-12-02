"""Per-future-action oracle supervision, separate from prompt identity and history."""
from __future__ import annotations

from types import MethodType

import numpy as np


def action_sources(reader, episode_index):
    mapping = reader.info.get("oracle_supervision_start_steps")
    if mapping is None:
        first = 0
    else:
        if str(episode_index) not in mapping:
            raise ValueError("Action-source map must explicitly describe every episode")
        first = mapping[str(episode_index)]
    length = reader.source_length(episode_index)
    if type(first) is not int or not 0 <= first < length:
        raise ValueError("Require a nonempty oracle suffix with an integer start")
    return (np.arange(length) >= first)[::reader.stride]


def future_source_mask(sources, horizon=16):
    sources = np.asarray(sources)
    if sources.ndim != 1 or sources.dtype != np.bool_ or not len(sources) or horizon < 1:
        raise ValueError("Require nonempty boolean action-source labels and a positive horizon")
    indices = np.minimum(np.arange(len(sources))[:, None]+np.arange(horizon), len(sources)-1)
    return sources[indices]


def validate_objective(objective):
    if objective not in ("all_future", "executed_first"):
        raise ValueError("Unknown action supervision objective")


def supervision_units(reader, episode_index, *, objective="all_future"):
    validate_objective(objective)
    sources = action_sources(reader, episode_index)
    return int(sources.sum() if objective == "executed_first" else future_source_mask(sources).sum())


def pair_source_mask(support_sources, target_sources, padded_length, horizon=16, *, objective="all_future"):
    validate_objective(objective)
    if not np.asarray(support_sources).all():
        raise ValueError("Support must be a complete expert episode")
    start, length = len(support_sources), len(target_sources)
    if start+length > padded_length:
        raise ValueError("Do not truncate support or target")
    mask = np.zeros((padded_length, horizon), dtype=np.float32)
    mask[start:start+length] = future_source_mask(target_sources, horizon)
    if objective == "executed_first":
        mask[:, 1:] = 0
    return mask


def attach_supervision(batch, rows, readers, padded_length, *, objective="all_future"):
    import torch
    masks = [pair_source_mask(np.concatenate([action_sources(readers[role], episode) for role, episode in row.support_keys]),
                              action_sources(readers[row.target_dataset], row.target_episode), padded_length, objective=objective)
             for row in rows]
    batch["oracle_chunk_mask"] = torch.from_numpy(np.stack(masks)).to(batch["prompt_mask"].device)
    return batch


def mask_decoder_loss(elementwise_loss, mask, prompt_mask, action_dim):
    """Compensate native ICRT's denominator so its reduction yields the oracle mean."""
    b, t, horizon = mask.shape
    if elementwise_loss.shape != (b*t, horizon*action_dim) or prompt_mask.shape != (b, t):
        raise ValueError("Unexpected decoder loss/mask dimensions")
    if ((mask != 0) & (mask != 1)).any() or (mask > prompt_mask[..., None]).any():
        raise ValueError("Oracle labels may only supervise target tokens")
    if mask.sum() <= 0:
        raise ValueError("Batch has no oracle action labels")
    expanded = mask[..., None].expand(b, t, horizon, action_dim).reshape_as(elementwise_loss)
    native_denominator = prompt_mask.sum()*horizon*action_dim+1e-6
    oracle_denominator = mask.sum()*action_dim+1e-6
    return elementwise_loss*expanded*(native_denominator/oracle_denominator)


def install_oracle_supervision(model):
    """Change training loss only; state-dict keys and inference remain unchanged."""
    if not model.pred_action_only or not model.no_prompt_loss or model.kl_div_loss or model.step_weight != 1:
        raise ValueError("Oracle masking requires the pinned action-only ICRT loss configuration")
    original_forward = model.forward
    decoder = model.icrt_action_decoder
    original_loss = decoder.loss

    def forward(self, sequences, *args, **kwargs):
        mask = sequences["oracle_chunk_mask"]
        prompt = sequences["prompt_mask"]
        # Keep prompt/mode inputs and executed action history exactly intact.
        def loss(latent, target):
            from action_codec import native_unit_loss
            # MLPHead.loss takes hidden features, not already decoded actions.
            prediction = decoder(latent)
            return mask_decoder_loss(native_unit_loss(decoder.loss_fn, prediction, target, self.action_dim),
                                     mask, prompt, self.action_dim)
        decoder.loss = loss
        try:
            return original_forward(sequences, *args, **kwargs)
        finally:
            decoder.loss = original_loss

    model.forward = MethodType(forward, model)
