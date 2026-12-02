"""ICLR on the pinned ICRT model: one visual-trace token between the state and the action token of every step.

Ported from ICLR_Libero (toannguyen1904/ICLR 1f0f7c7, iclr/models/policy_libero/iclr_libero.py) onto the ICRT class
of OPTIC's ICRT recipe (third_party/icrt), without editing any ICRT file:
  tokens per step     [state, trace, action] instead of [state, action]; the trace token embeds the step's
                      5-point gripper trace with one Linear(10, 768)
  outputs             the state token's output predicts the trace (MLP head, L1), the trace token's output
                      predicts the 16 future actions with ICRT's own action head
  training input      support trace tokens carry their labels; query trace tokens carry the label on a random
                      fraction of the query steps (fraction drawn per sequence) and zero elsewhere
  loss                (1 x action + 0.3 x trace) / 1.3, both on query steps only
  inference           two passes per step: the trace token is zero, the trace is predicted, then the step is
                      re-encoded with the predicted trace and the action is read from the trace token
Everything else (vision, proprio, mode embedding on query state tokens, action head, transformer) is ICRT's.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from typing import Optional

import torch
import torch.nn as nn

from icrt.models.losses import losses
from icrt.models.policy.action_head import MLPHead
from icrt.models.policy.icrt import ICRT
from icrt.models.policy.llama import precompute_freqs_cis

TRACE_PREFIX = "icrt_visual_trace_"


def random_flip_zeros(x: torch.Tensor) -> torch.Tensor:
    """ICLR random_util.random_flip_zeros: per row, set a uniformly random fraction of the zeros to one."""
    # Same draws as ICLR; masked assignment is replaced by where/rank so deterministic CUDA mode accepts it.
    batch, _ = x.shape
    zero_mask = x == 0
    count = (zero_mask.sum(dim=1).float() * torch.rand(batch, device=x.device)).long()
    scores = torch.where(zero_mask, torch.rand(x.shape, device=x.device), torch.full_like(x, float("inf")))
    rank = scores.argsort(dim=1).argsort(dim=1)
    return torch.where(zero_mask & (rank < count[:, None]), torch.ones_like(x), x)


class IclrTraceICRT(ICRT):
    def __init__(self, *args, num_visual_trace_points: int = 5, loss_w_visual_trace: float = 0.3,
                 random_mask_visual_trace: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.pred_action_only or self.kl_div_loss or self.step_weight != 1 or self.scale_action is not None \
                or self.rot_6d or self.use_delta_action or self.decoder_pred_head != "mlp":
            raise ValueError("The ICLR port supports the OPTIC recipe's action-only MLP ICRT configuration only")
        # Three tokens per step: size the inference KV cache and rotary table for 3 x seq_length tokens.
        seq_length = kwargs["seq_length"]
        self.llama.params.max_seq_len = 3 * seq_length
        self.llama.freqs_cis = precompute_freqs_cis(self.llama.params.dim // self.llama.params.n_heads,
                                                    self.llama.params.max_seq_len * 2)
        self.num_visual_trace_points = num_visual_trace_points
        self.random_mask_visual_trace = random_mask_visual_trace
        self.latent_len = self.attn_latent_len + 2
        self.icrt_visual_trace_encoder = nn.Linear(2 * num_visual_trace_points, self.latent_dim)
        self.icrt_visual_trace_decoder = MLPHead(input_dim=self.latent_dim, hidden_features=self.decoder_hidden_features,
                                                 output_dim=2 * num_visual_trace_points,
                                                 loss_fn=losses[self.sa_loss_fn](reduction="none"))
        total = self.loss_w_action + loss_w_visual_trace  # ICRT normalised its action weight to 1
        self.loss_w_visual_trace = loss_w_visual_trace / total
        self.loss_w_action = self.loss_w_action / total
        if kwargs.get("train", True):
            self.set_default_trainability(self.phase)
        else:
            self.eval()  # reallocates the KV cache at 3 x seq_length

    def preprocessing(self, observation, proprio, action, mode_id=None, mode_mask=None, *,
                      visual_trace: torch.Tensor, **kwargs) -> torch.Tensor:
        f_sa = super().preprocessing(observation, proprio, action, mode_id, mode_mask, **kwargs)
        batch, dim = f_sa.shape[0], f_sa.shape[-1]
        f_sa = f_sa.view(batch, -1, 2, dim)
        if visual_trace.shape[:2] != f_sa.shape[:2]:
            raise ValueError(f"Visual trace {tuple(visual_trace.shape)} does not cover the {f_sa.shape[1]} steps")
        f_v = self.icrt_visual_trace_encoder(visual_trace.to(self.icrt_visual_trace_encoder.weight.dtype))
        f_sva = torch.cat([f_sa[:, :, :1], f_v[:, :, None].to(f_sa.dtype), f_sa[:, :, 1:]], dim=2)
        return f_sva.view(batch, -1, dim)

    def forward(self, sequences: dict, *, forward_profiler=None, deduplicate_controlled_vision: bool = False):
        observation, proprio, action = sequences["observation"], sequences["proprio"], sequences["action"]
        prompt_mask, visual_trace = sequences["prompt_mask"], sequences["visual_trace"]  # visual_trace: B, T, 2n
        action = action[..., :self.action_dim]
        batch, steps = observation.shape[:2]
        trace_in = visual_trace
        if self.random_mask_visual_trace:
            keep = random_flip_zeros(1. - prompt_mask)  # support steps always keep their trace
            trace_in = visual_trace * keep[..., None].to(visual_trace.dtype)
        tokens = self.preprocessing(
            observation, proprio[:, :, 0], action[:, :, 0], mode_id=sequences.get("mode_id"), mode_mask=prompt_mask,
            require_mode_id=self.mode_conditioning == "learned", forward_profiler=forward_profiler,
            deduplicate_controlled_vision=deduplicate_controlled_vision,
            sequence_lengths=sequences.get("sequence_lengths"), support_num_steps=sequences.get("support_num_steps"),
            within_twin_index=sequences.get("within_twin_index"),
            vision_padding_observation=sequences.get("vision_padding_observation"), visual_trace=trace_in)
        out = self.llama(tokens, None).view(batch, steps, self.latent_len, self.latent_dim)
        out_v = out[:, :, 0].reshape(batch * steps, self.latent_dim)
        out_a = out[:, :, 1].reshape(batch * steps, self.latent_dim)
        action_loss = self.icrt_action_decoder.loss(out_a, action.reshape(batch * steps, -1))
        trace_loss = self.icrt_visual_trace_decoder.loss(out_v, visual_trace.reshape(batch * steps, -1))
        if self.no_prompt_loss:
            query = prompt_mask.reshape(batch * steps, 1)
            action_loss = (action_loss * query).sum() / (prompt_mask.sum() * self.action_dim * self.num_pred_steps + 1e-6)
            trace_loss = (trace_loss * query).sum() / (prompt_mask.sum() * 2 * self.num_visual_trace_points + 1e-6)
        else:
            action_loss, trace_loss = action_loss.mean(), trace_loss.mean()
        loss = self.scale_loss * (self.loss_w_action * action_loss + self.loss_w_visual_trace * trace_loss)
        return loss, {"action_loss": action_loss, "visual_trace_loss": trace_loss, "loss": loss}

    @torch.inference_mode()
    def forward_inference(self, sequences: dict, start_pos: int, pred_visual_trace: bool = True):
        """A complete prompt chunk (actions and traces for every step) only fills the cache and returns None.
        A query (one action and one trace fewer than steps) returns (actions [B, 16, 7], trace [B, 2n])."""
        observation, proprio = sequences["observation"], sequences["proprio"]
        action, visual_trace = sequences.get("action"), sequences.get("visual_trace")
        batch, steps = observation.shape[:2]
        width = 2 * self.num_visual_trace_points
        if action is not None:
            action = action[..., :self.action_dim]
        known = 0 if action is None else action.shape[1]
        if (0 if visual_trace is None else visual_trace.shape[1]) != known or known not in (steps, steps - 1):
            raise ValueError("Give actions and traces for every step (prompt) or for all but the last (query)")

        def pad(value, size):
            blank = proprio.new_zeros(batch, 1, size)
            return blank if value is None or not value.shape[1] else torch.cat([value.to(proprio.dtype), blank], dim=1)

        def run(trace):
            tokens = self.preprocessing(observation, proprio, action_in, mode_id=sequences.get("mode_id"),
                                        mode_mask=None, require_mode_id=False, visual_trace=trace)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = self.llama.forward_inference(tokens, start_pos, None)
            return out.view(batch, steps, self.latent_len, self.latent_dim)

        if known == steps:
            action_in = action
            run(visual_trace)
            return None
        action_in = pad(action, self.action_dim)
        trace_in = pad(visual_trace, width)
        out = run(trace_in)
        if pred_visual_trace:
            predicted = self.icrt_visual_trace_decoder.pred(out[:, -1, 0]).float()
            trace_in = torch.cat([trace_in[:, :-1], predicted[:, None].to(trace_in.dtype)], dim=1)
            out = run(trace_in)  # rewrites this step's cache entries with the predicted trace
        else:
            predicted = torch.zeros(batch, width, device=out.device)
        actions = self.icrt_action_decoder.pred(out[:, -1, 1]).view(batch, self.num_pred_steps, self.action_dim)
        return actions.float(), predicted


@contextmanager
def iclr_construction(**trace_options):
    """Make icrt.util.model_constructor build IclrTraceICRT with the unchanged ICRT arguments."""
    from unittest.mock import patch
    import icrt.util.model_constructor as constructor
    with patch.object(constructor, "ICRT", partial(IclrTraceICRT, **trace_options)):
        yield


def trace_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith(TRACE_PREFIX))
