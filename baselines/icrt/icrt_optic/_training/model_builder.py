"""Construct random ICRT policy weights with only the pretrained CrossMAE encoder."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import sys
from types import MethodType
from unittest.mock import patch

from pair_data import file_sha256


# The pinned ICRT model source: sha256 of the "<path> <sha256>" lines of the locked files, sorted by path and joined
# by newlines (source_digest); paths are relative to the OPTIC repository. source_file_lock.json records it as source_sha.
SOURCE_SHA = "235fd0dde9f7c4abe6757390247b58f8f89d4dd466bfbdf4f9be668bd1bf5ff4"
CROSSMAE_SHA256 = "2743c5a1ba4cbe296870a2f12a64d2653e7c257c7e8d25c3e2b197ace461f8fe"


def source_digest(files: dict[str, str]) -> str:
    return hashlib.sha256("\n".join(f"{path} {digest}" for path, digest in sorted(files.items())).encode()).hexdigest()


def construct_model(
    *, icrt_root: str | Path, config_dir: str | Path,
    crossmae_checkpoint: str | Path, device, context: int = 512,
    microbatch: int = 1, vision_chunk_images: int = 32,
    vision_cache_gib: float = 0,
    report_dir: str | Path,
    visual_trace: dict | None = None,
):
    import timm
    import torch
    import yaml

    root = Path(icrt_root).resolve()
    source_lock = json.loads((Path(__file__).parent / "source_file_lock.json").read_text())
    if source_lock["source_sha"] != SOURCE_SHA or source_digest(source_lock["files"]) != SOURCE_SHA:
        raise ValueError("Source lock does not describe the pinned ICRT model source")
    repository = root.parents[1]  # OPTIC: third_party/icrt -> repository root
    for relative_path, expected in source_lock["files"].items():
        if file_sha256(repository / relative_path) != expected:
            raise ValueError(f"Pinned ICRT source digest differs: {relative_path}")
    if not torch.cuda.is_available() or device.type != "cuda":
        raise RuntimeError("The complete pinned ICRT model requires NVIDIA CUDA")
    if file_sha256(crossmae_checkpoint) != CROSSMAE_SHA256:
        raise ValueError("CrossMAE checkpoint SHA256 mismatch")
    if vision_chunk_images < 1:
        raise ValueError("vision_chunk_images must be positive")
    torch.cuda.set_device(device)
    sys.path.insert(0, str(root))
    from icrt.data.vision_preprocess import VisionPreprocessor as ControlledVisionPreprocessor, VisionPreprocessConfig
    from icrt.util.args import ModelConfig, PolicyConfig, SharedConfig, VisionEncoderConfig
    from icrt.util.model_constructor import model_constructor

    config_dir = Path(config_dir).resolve()
    config = yaml.safe_load((config_dir / "model.yaml").read_text())
    config["shared_cfg"].update(seq_length=context, batch_size=microbatch)
    config["model_cfg"]["policy_cfg"]["scratch_llama_config"] = str(config_dir / "model_config/custom_transformer.json")
    config["model_cfg"]["policy_cfg"]["load_llama"] = False
    config["model_cfg"]["vision_encoder_cfg"]["vision_encoder"] = str(Path(crossmae_checkpoint).resolve())
    checkpoint_reads = []
    original_load = torch.load
    def load_vision_only(file, *args, **kwargs):
        path = Path(file if isinstance(file, (str, Path)) else file.name).resolve()
        if path != Path(crossmae_checkpoint).resolve():
            raise RuntimeError(f"Random policy initialization forbids loading {path}")
        checkpoint_reads.append(str(path))
        return original_load(file, *args, **kwargs)
    from contextlib import nullcontext
    if visual_trace is not None:
        # ICLR baseline: ICRT plus one visual-trace token per step (baselines/iclr/iclr_optic/model.py); ICRT itself is unchanged.
        from iclr_optic.model import iclr_construction
        construction = iclr_construction(**visual_trace)
    else:
        construction = nullcontext()
    with patch.object(torch, "load", side_effect=load_vision_only), construction:
        model = model_constructor(
            model_config=ModelConfig(
                policy_cfg=PolicyConfig(**config["model_cfg"]["policy_cfg"]),
                vision_encoder_cfg=VisionEncoderConfig(**config["model_cfg"]["vision_encoder_cfg"]),
            ),
            shared_config=SharedConfig(**config["shared_cfg"]), train=True,
        ).to(device)
    if not checkpoint_reads:
        raise ValueError("Expected the authorized pretrained vision encoder to load")
    vision_report = model.vision_encoder.checkpoint_load_report
    if vision_report is None:
        raise ValueError("Missing CrossMAE load report")
    vision_report.require_complete_backbone()
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    policy_hash = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not name.startswith("vision_encoder."):
            policy_hash.update(name.encode())
            policy_hash.update(parameter.detach().float().cpu().numpy().tobytes())
    initialization = {
        "kind": "random_policy_pretrained_frozen_vision", "random_seed": torch.initial_seed(),
        "policy_initial_sha256": policy_hash.hexdigest(), "policy_checkpoint_loaded": False,
        "checkpoint_files_read_during_construction": checkpoint_reads,
        "vision_checkpoint_sha256": CROSSMAE_SHA256,
    }
    (report_dir / "initial_weights.json").write_text(json.dumps(initialization, indent=2) + "\n")
    model.train()
    model.vision_encoder.eval()
    if any(parameter.requires_grad for parameter in model.vision_encoder.parameters()):
        raise ValueError("CrossMAE must remain frozen")

    # Same frozen encoder and state-dict keys, bounded image batches to avoid
    # retaining one very large ViT forward workspace for complete demonstrations.
    original_forward = model.vision_encoder.forward
    def bounded_forward(self, images):
        leading_shape = images.shape[:-3]
        flat = images.reshape(-1, *images.shape[-3:])
        chunks = [original_forward(flat[first:first + vision_chunk_images])
                  for first in range(0, len(flat), vision_chunk_images)]
        encoded = torch.cat(chunks, dim=0)
        return encoded.reshape(*leading_shape, *encoded.shape[1:])
    model.vision_feature_cache = None
    if vision_cache_gib > 0:
        from feature_cache import FrozenFeatureCache

        identity = hashlib.sha256(json.dumps({
            "weights": CROSSMAE_SHA256, "source": SOURCE_SHA,
            "preprocessing": timm.data.resolve_data_config(model.vision_encoder.model.pretrained_cfg),
            "pixel_contract": "saved_rgb_no_flip_no_rotation",
            "position": "frozen_vit_patch_features_before_trainable_vision_norm_and_pool",
        }, sort_keys=True).encode()).hexdigest()
        cache = FrozenFeatureCache(encoder=model.vision_encoder, original_forward=original_forward,
                                   capacity_gib=vision_cache_gib, chunk_images=vision_chunk_images,
                                   identity=identity)
        model.vision_feature_cache = cache
        def cached_forward(self, images):
            return cache.forward(images)
        model.vision_encoder.forward = MethodType(cached_forward, model.vision_encoder)
    else:
        model.vision_encoder.forward = MethodType(bounded_forward, model.vision_encoder)
    preprocessor = ControlledVisionPreprocessor(
        VisionPreprocessConfig.from_timm_data_config(
            timm.data.resolve_data_config(model.vision_encoder.model.pretrained_cfg)
        )
    ).to(device)
    trace_names = tuple(name for name, _ in model.named_parameters() if name.startswith("icrt_visual_trace_"))
    if bool(trace_names) != (visual_trace is not None):
        raise ValueError("Visual-trace parameters must exist exactly when the ICLR trace is enabled")
    parameter_counts = {
        "total": sum(parameter.numel() for name, parameter in model.named_parameters() if name not in trace_names),
        "trainable": sum(parameter.numel() for name, parameter in model.named_parameters()
                         if parameter.requires_grad and name not in trace_names),
    }
    if parameter_counts != {"total": 177380464, "trainable": 91583344}:
        raise ValueError(f"Unexpected small ICRT architecture: {parameter_counts}")
    if trace_names:
        parameter_counts["visual_trace_trainable"] = sum(
            parameter.numel() for name, parameter in model.named_parameters()
            if name in trace_names and parameter.requires_grad)
    return model, preprocessor, config, {
        "parameter_counts": parameter_counts,
        "source_file_lock_sha256": file_sha256(Path(__file__).parent / "source_file_lock.json"),
        "feature_cache": model.vision_feature_cache.stats() if model.vision_feature_cache else None,
        "vision_report": vision_report.as_dict(),
        "initialization": initialization,
    }


def make_optimizer(model, *, learning_rate: float, weight_decay: float = 0.01):
    import torch
    from icrt.util.misc import add_weight_decay

    return torch.optim.AdamW(
        add_weight_decay(model, weight_decay), lr=learning_rate, betas=(0.9, 0.95),
    )
