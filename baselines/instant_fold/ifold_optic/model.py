"""Upstream Instant-Fold DenoiseActor for one arm, with a 6-D rotation added to the predicted pose.

The released model predicts, per hand and step, a 3-D position (flow matching) and a gripper logit (BCE), and encodes
hand states [x, y, z, closed] (4-D). OPTIC needs end-effector rotation, so `DenoiseActorRot` widens these by the 6-D
rotation of common.py, keeping every other part of the upstream model unchanged:

  hand state (proprio, demo states, current-frame hand token)   4-D -> 10-D [xyz, rot6d, closed]
  noisy pose token input (traj_encoder)                          3-D -> 9-D  [xyz, rot6d]
  pose heads (trajectory and keypose position_predictor)         3   -> 9 outputs
  flow-matching target and MSE loss                              over xyz -> over xyz and rot6d
The rotation is absolute (camera frame) in both the trajectory and the keypose, and is not normalized (6-D rotation
entries lie in [-1, 1]); xyz keeps upstream's relative deltas and workspace / keypose normalizers. 3D RoPE still uses
the xyz positions only. Gripper loss, scheduler (rectified flow, 10 steps), attention stack, DINOv3 lifting, demo
dense spatio-temporal encoder and state event memory are upstream code, imported unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

POSE_DIM = 9  # xyz + rot6d
STATE_DIM = 10


# config.json of facebook/dinov3-vits16plus-pretrain-lvd1689m (gated on Hugging Face; identical public copy on
# ModelScope, transformers_version 4.56.0.dev0). Only the architecture is taken from it: every backbone weight is
# overwritten by the released encoder's merged_dino_state_dict (load_pretrained_encoder), so no gated download is needed.
DINO_HF_ID = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
DINO_CONFIG = dict(hidden_act="silu", hidden_size=384, image_size=224, intermediate_size=1536, key_bias=False,
                   layer_norm_eps=1e-05, layerscale_value=1.0, mlp_bias=True, num_attention_heads=6, num_channels=3,
                   num_hidden_layers=12, num_register_tokens=4, patch_size=16, pos_embed_jitter=None,
                   pos_embed_rescale=2.0, pos_embed_shift=None, proj_bias=True, query_bias=True, rope_theta=100.0,
                   use_gated_mlp=True, value_bias=True, attention_dropout=0.0, drop_path_rate=0.0)


def install_dino_config() -> None:
    """Make upstream's AutoModel.from_pretrained(DINO_HF_ID) build the architecture from DINO_CONFIG (random weights,
    replaced by the released encoder) instead of downloading the gated checkpoint."""
    import transformers
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    original = transformers.AutoModel.from_pretrained
    if getattr(original, "_ifold_optic", False):
        return

    def from_pretrained(name, *args, **kwargs):
        if name == DINO_HF_ID:
            return DINOv3ViTModel(DINOv3ViTConfig(**DINO_CONFIG))
        return original(name, *args, **kwargs)
    from_pretrained._ifold_optic = True
    transformers.AutoModel.from_pretrained = from_pretrained


def import_upstream(code: Path):
    code = str(Path(code).resolve())
    if code not in sys.path:
        sys.path.insert(0, code)
    from model.diffusion.denoise_actor import DenoiseActor
    return DenoiseActor


def paper_config() -> dict:
    """Upstream configs/paper/demo_dense4_stateevt.yaml + policy_train.py model construction, for one hand.
    demo_context_grad_mode auto resolves to detach_demo_context = (demo_temporal_mode == "per_frame"), i.e. False for
    dense_st: the demo encoder is trained."""
    return dict(dino_model="dinov3_vits16_plus", nhand=1, nhist=1, num_scene_tokens=64, embedding_dim=384,
                denoise_timesteps=10, use_depth=True, predict_keypose=True, keypose_loss_weight=0.5,
                use_multi_layer=True, relative=True, conditioning_mode="demo", use_demo_state_event_memory=True,
                demo_context_hand_tokens=True, demo_temporal_mode="dense_st", demo_st_layers=4,
                demo_spatial_alibi=True, demo_summary_tokens=4, demo_summary_layers=1, detach_demo_context=False)


def build_model(code: Path, device: str = "cuda", **overrides):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    DenoiseActor = import_upstream(code)
    install_dino_config()

    class DenoiseActorRot(DenoiseActor):
        def __init__(self, mode_token: bool = False, **kwargs):
            super().__init__(**kwargs)
            D = self.embedding_dim
            # Unified model only (added, as ICRT's mode token): a learned rule embedding, 0 = object (also used for
            # match), 1 = location, added to the current-state token. Zero-initialised, so training starts from the
            # single-rule architecture. Single-rule models have none (their checkpoints are unchanged).
            self.mode_embed = None
            if mode_token:
                self.mode_embed = nn.Embedding(2, D)
                nn.init.zeros_(self.mode_embed.weight)
            self.traj_encoder = nn.Linear(POSE_DIM, D)
            self.encoder.STATE_DIM = STATE_DIM
            self.encoder.state_encoder = nn.Sequential(nn.Linear(STATE_DIM, D), nn.ReLU(), nn.Linear(D, D),
                                                       nn.LayerNorm(D))
            head = self.prediction_head
            if head.demo_state_event_encoder is not None:
                head.demo_state_event_encoder = nn.Sequential(nn.Linear(STATE_DIM, D), nn.ReLU(), nn.Linear(D, D),
                                                              nn.LayerNorm(D))
            head.position_predictor[-1] = nn.Linear(D, POSE_DIM)
            if self.predict_keypose:
                head.keypose_position_predictor[-1] = nn.Linear(D, POSE_DIM)

        def encode_inputs(self, *args, mode=None, **kwargs):
            out = super().encode_inputs(*args, **kwargs)
            if self.mode_embed is None:
                return out
            if mode is None:
                raise ValueError("the unified model needs a rule id (mode) for every sample")
            out = list(out)
            out[5] = out[5] + self.mode_embed(mode.long()).to(out[5].dtype)[:, None, :]   # proprio tokens (B, n, D)
            return tuple(out)

        # training entry (upstream forward with run_inference False), plus the unified model's rule id
        def forward(self, gt_trajectory, trajectory_mask, rgb_demo, depth_demo, K_demo, demo_states, rgb_curr,
                    depth_curr, K_curr, proprio, demo_frame_mask=None, gt_keypose=None, mode=None):
            return self.compute_loss(gt_trajectory, gt_keypose=gt_keypose, rgb_demo=rgb_demo, depth_demo=depth_demo,
                                     K_demo=K_demo, demo_states=demo_states, rgb_curr=rgb_curr,
                                     depth_curr=depth_curr, K_curr=K_curr, proprio=proprio,
                                     trajectory_mask=trajectory_mask, demo_frame_mask=demo_frame_mask, mode=mode)

        # upstream compute_loss (lv2_batch_size == 1 path) with pose = xyz + rot6d and gripper last
        def compute_loss(self, gt_trajectory, gt_keypose=None, rgb_demo=None, depth_demo=None, K_demo=None,
                         demo_states=None, rgb_curr=None, depth_curr=None, K_curr=None, proprio=None,
                         trajectory_mask=None, demo_frame_mask=None, cached_demo_feats=None, cached_demo_pos=None,
                         language_instructions=None, fixed_inputs=None, mode=None):
            fixed_inputs = fixed_inputs or self.encode_inputs(
                rgb_demo, depth_demo, K_demo, demo_states, rgb_curr, depth_curr, K_curr, proprio,
                demo_frame_mask=demo_frame_mask, cached_demo_feats=cached_demo_feats,
                cached_demo_pos=cached_demo_pos, language_instructions=language_instructions, mode=mode)
            gt_norm = self.normalize_pos(gt_trajectory)            # xyz normalized, rot6d and gripper unchanged
            B, H_traj, nhand, _ = gt_norm.shape
            if self.predict_keypose:
                if gt_keypose.dim() == 3:
                    gt_keypose = gt_keypose.unsqueeze(1)
                if self._relative:
                    gt_keypose_rel = gt_keypose.clone()
                    gt_keypose_rel[..., :3] = gt_keypose[..., :3] - fixed_inputs[0][..., :3]
                    gt_keypose_norm = self._normalize_keypose(gt_keypose_rel)
                else:
                    gt_keypose_norm = self.normalize_pos(gt_keypose)
            timesteps = self.position_scheduler.sample_noise_step(B, gt_norm.device)
            traj_noise = torch.randn_like(gt_norm[..., :POSE_DIM])
            noisy_traj = self._add_noise_per_hand(gt_norm[..., :POSE_DIM], traj_noise, timesteps, nhand)
            if self.predict_keypose:
                keypose_noise = torch.randn_like(gt_keypose_norm[..., :POSE_DIM])
                noisy_keypose = self._add_noise_per_hand(gt_keypose_norm[..., :POSE_DIM], keypose_noise, timesteps,
                                                         nhand)
                noisy_input = torch.cat([noisy_keypose, noisy_traj], dim=1)
            else:
                noisy_input = noisy_traj
            pred, _, _ = self.policy_forward_pass(noisy_input, timesteps, fixed_inputs)
            keypose_pred, traj_pred = (pred[:, :1], pred[:, 1:]) if self.predict_keypose else (None, pred)
            target_traj = self._build_flow_target(traj_noise, gt_norm[..., :POSE_DIM], nhand)
            mask = trajectory_mask.unsqueeze(-1).unsqueeze(-1) if trajectory_mask is not None else None
            pos_l = F.mse_loss(traj_pred[..., :POSE_DIM], target_traj, reduction="none")
            grp_l = F.binary_cross_entropy_with_logits(traj_pred[..., POSE_DIM:], gt_norm[..., POSE_DIM:],
                                                       reduction="none")
            if mask is not None:
                pos_l = (pos_l * mask).sum() / (mask.sum() * nhand * POSE_DIM + 1e-6)
                grp_l = (grp_l * mask).sum() / (mask.sum() * nhand + 1e-6)
            else:
                pos_l, grp_l = pos_l.mean(), grp_l.mean()
            total = pos_l + grp_l
            keypose_l = gt_norm.new_zeros(())
            if self.predict_keypose:
                target_kp = self._build_flow_target(keypose_noise, gt_keypose_norm[..., :POSE_DIM], nhand)
                keypose_l = (F.mse_loss(keypose_pred[..., :POSE_DIM], target_kp)
                             + F.binary_cross_entropy_with_logits(keypose_pred[..., POSE_DIM:],
                                                                  gt_keypose_norm[..., POSE_DIM:]))
                total = total + self.keypose_loss_weight * keypose_l
            zero = gt_norm.new_zeros(())
            return total, pos_l, grp_l, keypose_l, zero, zero, zero, zero

        # upstream conditional_sample with a 9-D pose
        def conditional_sample(self, trajectory, device, fixed_inputs, num_keyframe_steps=1):
            self.position_scheduler.set_timesteps(self.n_steps, device=device)
            B, _, nhand, _ = trajectory.shape
            pos, grip = trajectory, None
            for t_ind, t in enumerate(self.position_scheduler.timesteps):
                pred, _, _ = self.policy_forward_pass(pos, t.expand(B), fixed_inputs)
                pos = self._denoise_step_per_hand(pred[..., :POSE_DIM], t_ind, pos, nhand)
                if t_ind == len(self.position_scheduler.timesteps) - 1:
                    grip = (pred[..., -1:].sigmoid() > 0.5).float().contiguous()
            return torch.cat([pos, grip], dim=-1)

        @torch.no_grad()
        def sample(self, rgb_demo, depth_demo, K_demo, demo_states, rgb_curr, depth_curr, K_curr, proprio,
                   demo_frame_mask=None, horizon=4, mode=None):
            """Upstream forward(run_inference=True): returns (keypose (B,1,1,10), trajectory (B,H,1,10)), the
            trajectory as relative xyz deltas + absolute rot6d + closed, the keypose as an xyz delta from the
            current position + absolute rot6d + closed."""
            fixed_inputs = self.encode_inputs(rgb_demo, depth_demo, K_demo, demo_states, rgb_curr, depth_curr,
                                              K_curr, proprio, demo_frame_mask=demo_frame_mask, mode=mode)
            B = proprio.shape[0]
            H_total = horizon + (1 if self.predict_keypose else 0)
            noisy = torch.randn(B, H_total, self.nhand, POSE_DIM, device=proprio.device)
            latent = self.conditional_sample(noisy, proprio.device, fixed_inputs)
            if self.predict_keypose and self._relative:
                result = torch.cat([self._unnormalize_keypose(latent[:, :1]), self.unnormalize_pos(latent[:, 1:])], 1)
            else:
                result = self.unnormalize_pos(latent)
            result[..., -1] = result[..., -1].clamp(0.0, 1.0)
            return (result[:, :1], result[:, 1:]) if self.predict_keypose else (None, result)

    config = {**paper_config(), **overrides, "device": device}
    return DenoiseActorRot(**config).to(device), config
# build_model(code, mode_token=True) builds the unified model; mode_token is stored in the run's config.json "model".


def load_pretrained_encoder(policy, path: Path, device: str = "cuda") -> dict:
    """Upstream policy_train.py: load the released encoder (feature projection + merged LoRA DINOv3) and freeze the
    projection (pretrained_projection_mode: freeze). Returns what was loaded."""
    import torch
    from instant_fold.policy_train import align_state_dict_to_module_keys
    pretrained = torch.load(path, map_location=device, weights_only=False)
    policy.encoder.feature_projection.load_state_dict(pretrained["feature_projection"])
    if "merged_dino_state_dict" not in pretrained:
        raise ValueError(f"{path} has no merged_dino_state_dict; the backbone would keep random weights")
    dino = policy.encoder.semantic_field.feature_extractor.model
    dino.load_state_dict(align_state_dict_to_module_keys(pretrained["merged_dino_state_dict"], dino,
                                                         "merged DINO backbone"))
    loaded = {"feature_projection": True, "merged_dino": True, "epoch": pretrained.get("epoch")}
    for p in policy.encoder.feature_projection.parameters():
        p.requires_grad = False
    return loaded
