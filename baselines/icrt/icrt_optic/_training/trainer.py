#!/usr/bin/env python3
"""Random-policy ICRT training with a frozen pretrained CrossMAE encoder, shared by OPTIC Suites 1, 2 and 3.

The native (delta) codec supervises all 16 future actions, and every pair comes from the pair file built by
icrt_optic.training. Single GPU: python trainer.py ...; data parallel through torch.distributed.run.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np

from pair_data import CONDITION_MODES, INPUT_ABLATIONS, EpisodeReader, PairPlan, audit_pairs, file_sha256, join_pair
from model_builder import CROSSMAE_SHA256, SOURCE_SHA, construct_model, make_optimizer
from run_state import atomic_json, capture_rng, load_checkpoint, publish_checkpoint_alias, save_checkpoint, require_fresh_run


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icrt-root", type=Path, required=True, help="the ICRT model code (third_party/icrt)")
    parser.add_argument("--config-dir", type=Path, required=True, help="the model configuration (baselines/icrt/config)")
    parser.add_argument("--dataset-roots", type=Path, required=True, help="JSON mapping role keys to LeRobot roots")
    parser.add_argument("--pairs", type=Path, required=True, help="Pair JSONL written by icrt_optic.training")
    parser.add_argument("--suite-id", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--condition", choices=tuple(CONDITION_MODES), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crossmae-checkpoint", type=Path)
    parser.add_argument("--data-receipt", type=Path, help="Immutable download/revision/hash receipt from data preparation")
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--target-batch", type=int, default=8, help="Global distinct targets per update; unified has twice this many sequences")
    parser.add_argument("--microbatch", type=int, default=1, help="Per-GPU sequences per forward")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--stride", type=int, choices=(1, 2), default=2)
    parser.add_argument("--fps", type=int, choices=(10,), default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lr-floor", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--vision-chunk-images", type=int, default=32)
    parser.add_argument("--vision-cache-gib", type=float, default=0, help="Per-rank native-dtype frozen patch-feature CPU RAM LRU; 0 disables")
    parser.add_argument("--sparse-images", type=int, choices=(0, 1), default=1,
                        help="Decode/preprocess only absent frozen-feature keys; requires the CPU feature cache")
    parser.add_argument("--signals-cache-mib", type=int, default=256)
    parser.add_argument("--deterministic", type=int, choices=(0, 1), default=1)
    parser.add_argument("--preprocess-chunk-steps", type=int, default=32)
    parser.add_argument("--cache-episodes", type=int, default=4)
    parser.add_argument("--decode-workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--cpu-interop-threads", type=int, default=1)
    parser.add_argument("--arrow-io-threads", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--save-passes", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--update-budget", type=int, help="Immutable exact optimizer schedule length")
    parser.add_argument("--max-updates", type=int, help="Absolute update ceiling for smoke runs")
    parser.add_argument("--action-objective", choices=("all_future", "executed_first"), default="all_future")
    parser.add_argument("--action-codec", choices=("absolute", "delta"), default="absolute",
                        help="absolute: frozen absolute-position xyz; delta: native delta actions as in ICRT")
    parser.add_argument("--vision-only-support", action="store_true",
                        help="Blank the support demonstration's proprio and control coordinates (images + EOS only)")
    parser.add_argument("--input-ablation", choices=tuple(INPUT_ABLATIONS), default="none",
                        help="Zero the state (all_state) or the images (all_image) of support and target, in training and evaluation")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--visual-trace-labels", type=Path,
                        help="ICLR baseline: per-episode visual-trace labels (iclr_optic.training); adds a trace token")
    parser.add_argument("--visual-trace-loss-weight", type=float, default=0.3)
    args = parser.parse_args()
    if (args.fps, args.stride) != (10, 1):
        parser.error("The OPTIC data are native 10 Hz: use --fps 10 --stride 1")
    if min(args.passes, args.target_batch, args.microbatch, args.context, args.save_every,
           args.vision_chunk_images, args.preprocess_chunk_steps, args.cpu_threads,
           args.cpu_interop_threads, args.arrow_io_threads) < 1:
        parser.error("Counts, context, and chunk sizes must be positive")
    if not 0 < args.lr_floor <= args.lr or args.clip_grad_norm <= 0:
        parser.error("Require 0 < lr_floor <= lr and positive gradient clipping norm")
    if args.vision_cache_gib < 0 or args.cache_episodes < 0 or args.decode_workers < 0:
        parser.error("Cache sizes and decode worker counts cannot be negative")
    if not 0 < args.signals_cache_mib <= 256:
        parser.error("Numeric signal cache must be bounded at no more than 256 MiB")
    if not args.audit_only and args.crossmae_checkpoint is None:
        parser.error("Training requires the SHA-pinned CrossMAE encoder; policy weights are random")
    return args


def load_readers(args, required_roles=None):
    document = json.loads(args.dataset_roots.read_text())
    roots = document.get("dataset_roots", document)
    # Registry values can be paths or records with an explicit root.
    return {
        name: EpisodeReader(value["root"] if isinstance(value, dict) else value,
                            stride=args.stride, cache_episodes=args.cache_episodes,
                            decode_workers=args.decode_workers)
        for name, value in roots.items() if required_roles is None or name in required_roles
    }


def schedule(args, plan):
    groups = [plan.groups(condition=args.condition, pass_index=epoch, seed=args.seed,
                          target_batch=args.target_batch) for epoch in range(args.passes)]
    target_keys = None
    for epoch, epoch_groups in enumerate(groups):
        keys = {group[0].target_key for batch in epoch_groups for group in batch}
        if not keys or (target_keys is not None and keys != target_keys):
            raise ValueError(f"Pass {epoch} changed the target coverage pool")
        target_keys = keys
    from pair_budget import limit_groups
    return limit_groups(groups, args.update_budget)


def build_batch_dense(rows, readers, preprocessor, device, *, padded_length, chunk_steps, feature_cache=None,
                      vision_only_support=False, input_ablation="none"):
    import torch

    joined = [join_pair(tuple(readers[role].read(episode) for role, episode in row.support_keys),
                        readers[row.target_dataset].read(row.target_episode), horizon=16,
                        vision_only_support=vision_only_support, input_ablation=input_ablation)
              for row in rows]
    arrays = {}
    for key in joined[0]:
        shape = (len(joined), padded_length, *joined[0][key].shape[1:])
        arrays[key] = np.zeros(shape, dtype=joined[0][key].dtype)
        for batch_index, item in enumerate(joined):
            actual = len(item[key])
            if actual > padded_length:
                raise ValueError("Complete support/query exceeds globally agreed padding bucket")
            arrays[key][batch_index, :actual] = item[key]
    raw = torch.from_numpy(arrays.pop("observation"))
    # All raw pixels preserve the published direction; standard CrossMAE
    # resize/crop/normalize is the only image transform.
    observations = [preprocessor(raw[:, first:first + chunk_steps].to(device))
                    for first in range(0, padded_length, chunk_steps)]
    batch = {key: torch.from_numpy(value).to(device) for key, value in arrays.items()}
    batch["observation"] = torch.cat(observations, dim=1)
    batch["mode_id"] = torch.tensor([row.mode_id for row in rows], dtype=torch.long, device=device)
    if feature_cache is not None:
        from feature_cache import image_keys
        feature_cache.set_keys(image_keys(rows, readers, padded_length, input_ablation))
    return batch


def build_batch(rows, readers, preprocessor, device, *, padded_length, chunk_steps, feature_cache=None,
                sparse_source=None, action_objective="all_future", vision_only_support=False, trace_labels=None,
                input_ablation="none"):
    from action_supervision import attach_supervision
    if sparse_source is not None and feature_cache is not None:
        batch = sparse_source.build_batch(rows, preprocessor, device, padded_length=padded_length,
                                          chunk_steps=chunk_steps, feature_cache=feature_cache,
                                          vision_only_support=vision_only_support, input_ablation=input_ablation)
    else:
        batch = build_batch_dense(rows, readers, preprocessor, device, padded_length=padded_length,
                                  chunk_steps=chunk_steps, feature_cache=feature_cache,
                                  vision_only_support=vision_only_support, input_ablation=input_ablation)
    batch = attach_supervision(batch, rows, readers, padded_length, objective=action_objective)
    if trace_labels is not None:
        import torch
        batch["visual_trace"] = torch.from_numpy(trace_labels.batch(rows, padded_length)).to(device)
    return batch


def local_microbatches(target_groups, *, rank, world_size, microbatch):
    selected = [row for group in target_groups[rank::world_size] for row in group]
    return [selected[first:first + microbatch] for first in range(0, len(selected), microbatch)]


def learning_rate(update, total_updates, peak, floor):
    warmup = max(1, math.ceil(total_updates * 0.05))
    if update < warmup:
        return peak * (update + 1) / warmup
    fraction = min(1.0, (update - warmup) / max(1, total_updates - warmup - 1))
    return floor + (peak - floor) * (1 + math.cos(math.pi * fraction)) / 2


def main():
    args = parse_args()
    from action_codec import select_codec
    select_codec(args.action_codec, fps=args.fps)  # before any encode/contract/loss call in this process
    # Set explicit CPU pools before opening any Arrow dataset and before CUDA
    # initializes. Eager Torch, JPEG and Arrow have separate bounded pools.
    if args.deterministic:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8") not in (":4096:8", ":16:8"):
            raise ValueError("Deterministic training requires a reproducible cuBLAS workspace")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    import torch
    import pyarrow

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(args.cpu_interop_threads)
    pyarrow.set_cpu_count(args.cpu_threads)
    pyarrow.set_io_thread_count(args.arrow_io_threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan = PairPlan(args.pairs, suite_id=args.suite_id)
    required_roles = {row.target_dataset for row in plan.rows} | {row.support_dataset for row in plan.rows}
    readers = load_readers(args, required_roles)
    source_fps = {reader.source_fps for reader in readers.values()}
    if len(source_fps) != 1 or next(iter(source_fps)) / args.stride != args.fps:
        raise ValueError(f"Datasets record at {sorted(source_fps)} Hz; --fps {args.fps} with --stride {args.stride} does not match")
    source_fps = next(iter(source_fps))
    audit = audit_pairs(plan, readers, context=args.context)
    from action_codec import contract
    from action_supervision import action_sources, supervision_units
    unique_targets = {(row.target_dataset, row.target_episode) for row in plan.rows}
    unique_supports = {key for row in plan.rows for key in row.support_keys}
    if any(not action_sources(readers[role], index).all() for role, index in unique_supports):
        raise ValueError("Correction trajectories cannot be used as expert support")
    audit["oracle_supervision"] = {
        "action_objective": args.action_objective,
        "action_representation": contract(),
        "supervised_action_offsets": [0] if args.action_objective == "executed_first" else list(range(16)),
        "target_episodes": len(unique_targets),
        "oracle_action_vectors_per_pass": sum(supervision_units(readers[role], index, objective=args.action_objective) for role, index in unique_targets),
        "complete_expert_support_only": True,
    }
    from pair_budget import validate_cursor
    all_groups = schedule(args, plan)
    if len(all_groups) != args.passes:
        raise ValueError("Declared passes must end at the optimizer budget partial final pass")
    if args.stride != 1 or (args.action_codec == "absolute" and args.action_objective != "executed_first"):
        raise ValueError("Require stride 1 (native rate); the absolute codec also requires executed_first")
    audit["action_representation"] = contract()
    audit["support_coordinate_tokens"] = "blank_images_and_eos_only" if args.vision_only_support else "native"
    if args.input_ablation != "none":
        if args.vision_only_support:
            raise ValueError("--vision-only-support and --input-ablation are separate experiments")
        audit["input_ablation"] = {"name": args.input_ablation, "zeroed": list(INPUT_ABLATIONS[args.input_ablation])}
    audit["condition"] = args.condition
    trace_labels = None
    if args.visual_trace_labels is not None:
        from iclr_optic.visual_trace import TraceLabels
        trace_labels = TraceLabels(args.visual_trace_labels)
        audit["visual_trace"] = {**trace_labels.meta, "labels_sha256": file_sha256(args.visual_trace_labels),
                                 "episodes_checked": trace_labels.check(plan.rows, readers),
                                 "loss_weight": args.visual_trace_loss_weight}
    audit["coverage_passes"] = args.passes
    audit["updates_per_pass"] = [len(groups) for groups in all_groups]
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if rank == 0:
        atomic_json(args.output_dir / "data_audit.json", audit)
    if args.audit_only:
        if rank == 0:
            print(json.dumps(audit, sort_keys=True), flush=True)
        return

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    device = torch.device("cuda", local_rank)
    torch.use_deterministic_algorithms(bool(args.deterministic))
    torch.backends.cudnn.deterministic = bool(args.deterministic)
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(device)
    if world_size > 1:
        from datetime import timedelta
        dist.init_process_group("nccl", timeout=timedelta(seconds=600))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    core, preprocessor, config, model_report = construct_model(
        icrt_root=args.icrt_root, config_dir=args.config_dir,
        crossmae_checkpoint=args.crossmae_checkpoint, device=device,
        context=args.context, microbatch=args.microbatch,
        vision_chunk_images=args.vision_chunk_images,
        vision_cache_gib=args.vision_cache_gib,
        report_dir=args.output_dir / f"weight_audit_rank{rank}",
        visual_trace=None if trace_labels is None else {
            "num_visual_trace_points": trace_labels.width // 2,
            "loss_w_visual_trace": args.visual_trace_loss_weight, "random_mask_visual_trace": True},
    )
    from action_supervision import install_oracle_supervision, supervision_units
    install_oracle_supervision(core)
    model = DistributedDataParallel(core, device_ids=[local_rank], broadcast_buffers=False,
                                    gradient_as_bucket_view=True, find_unused_parameters=False) if world_size > 1 else core
    optimizer = make_optimizer(core, learning_rate=args.lr, weight_decay=args.weight_decay)
    sparse_source = None
    if args.sparse_images and core.vision_feature_cache is not None:
        from sparse_images import SparseEpisodeSource
        sparse_source = SparseEpisodeSource(readers, signals_cache_mib=args.signals_cache_mib)
    source_names = [*sorted(path.name for path in Path(__file__).parent.glob("*.py") if path.name != "__init__.py"),
                    "source_file_lock.json"]
    source_hashes = {name: file_sha256(Path(__file__).parent / name) for name in source_names}
    own_source_hash = hashlib.sha256("".join(source_hashes.values()).encode()).hexdigest()
    binding = {
        "source_sha": SOURCE_SHA, "adapter_sha256": own_source_hash,
        "training_source_hashes": source_hashes,
        "suite_id": args.suite_id, "condition": args.condition,
        "pair_sha256": plan.sha256, "dataset_registry_sha256": file_sha256(args.dataset_roots),
        "dataset_info_sha256": audit["dataset_info_sha256"],
        "data_receipt_sha256": file_sha256(args.data_receipt) if args.data_receipt else None,
        "released_sha256": None, "crossmae_sha256": CROSSMAE_SHA256,
        "initialization": model_report["initialization"],
        "source_fps": source_fps, "effective_fps": args.fps, "stride": args.stride,
        "action_resampling": audit["action_resampling"], "native_control_fps": source_fps,
        "native_action_hold_steps": args.stride, "support_truncation": False,
        "horizon": 16, "context": args.context, "cameras": audit["cameras"],
        "vision_only_support": bool(args.vision_only_support),
        "world_size": world_size, "microbatch": args.microbatch,
        "global_target_batch": args.target_batch, "passes": args.passes,
        "update_budget": args.update_budget,
        "seed": args.seed, "lr_peak": args.lr, "lr_floor": args.lr_floor,
        "weight_decay": args.weight_decay, "clip_grad_norm": args.clip_grad_norm,
        "vision_chunk_images": args.vision_chunk_images,
        "vision_cache_gib_per_rank": args.vision_cache_gib,
        "vision_cache_precision": "native_lossless",
        "sparse_images": bool(sparse_source is not None),
        "signals_cache_mib": args.signals_cache_mib,
        "deterministic_algorithms": bool(args.deterministic),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cpu_threads": args.cpu_threads, "cpu_interop_threads": args.cpu_interop_threads,
        "arrow_io_threads": args.arrow_io_threads, "decode_workers": args.decode_workers,
        "preprocess_chunk_steps": args.preprocess_chunk_steps,
        "action_objective": args.action_objective,
        "action_representation": contract(),
        "supervised_action_offsets": [0] if args.action_objective == "executed_first" else list(range(16)),
        "execution_contract": "first_prediction_only; future offsets untrained, no temporal ensembling" if args.action_objective == "executed_first" else "native_first_prediction",
        "loss_reduction": "global_oracle_action_vector_weighted",
        "oracle_supervision": "each future action source; support/padding/model labels excluded; real history intact",
        "match_mode_id": 0,
        "match_topology": "frozen_train_match",
        "schedule_sha256": hashlib.sha256(json.dumps(
            [[[row.pair_id for row in group] for group in batch] for groups in all_groups for batch in groups],
            separators=(",", ":"),
        ).encode()).hexdigest(),
        "model_config": config,
    }
    if trace_labels is not None:
        binding["visual_trace"] = audit["visual_trace"]
    if args.input_ablation != "none":  # bindings without an ablation have no input_ablation field
        binding["input_ablation"] = args.input_ablation
    progress = {"pass_index": 0, "next_update_in_pass": 0, "optimizer_updates": 0,
                "sequence_exposures": 0, "target_frames": {mode: 0 for mode in ("object", "location", "match")},
                "target_frames_20hz": {mode: 0 for mode in ("object", "location", "match")},
                "support_frames": 0, "support_frames_20hz": 0}
    latest = args.output_dir / "latest.pt"
    if args.resume:
        progress = load_checkpoint(latest, model=core, optimizer=optimizer,
                                   binding=binding, rank=rank, device=device)
        atomic_json(args.output_dir / f"resume_audit_rank{rank}.json", {
            "source": str(latest), "checkpoint_sha256": file_sha256(latest),
            "progress": progress, "optimizer_state_entries": len(optimizer.state),
            "optimizer_steps": sorted({float(value["step"]) for value in optimizer.state.values() if "step" in value}),
            "schema": "icrt_v2_complete_checkpoint_v1", "same_experiment_binding_verified": True,
            "rng_restored": True,
        })
    else:
        require_fresh_run(args.output_dir, rank=rank, distributed=dist if world_size > 1 else None)
    validate_cursor(progress, all_groups)
    if rank == 0:
        atomic_json(args.output_dir / "binding.json", binding)
        atomic_json(args.output_dir / "model_audit.json", model_report)
    stopped = False
    def stop_requested(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)

    def reduce_scalar(value, op=dist.ReduceOp.SUM):
        tensor = torch.tensor(value, dtype=torch.long, device=device)
        if world_size > 1:
            dist.all_reduce(tensor, op=op)
        return int(tensor.item())

    last_saved_update = -1
    def publish(path):
        nonlocal last_saved_update
        rng = capture_rng(device)
        states = [None] * world_size
        if world_size > 1:
            dist.all_gather_object(states, rng)
        else:
            states[0] = rng
        if rank == 0:
            save_checkpoint(path, model=core, optimizer=optimizer, binding=binding,
                            progress=progress, rng_by_rank=states)
        if rank == 0:
            atomic_json(args.output_dir / "progress.json", progress)
        if world_size > 1:
            dist.barrier()
        last_saved_update = progress["optimizer_updates"]

    total_updates = sum(len(groups) for groups in all_groups)
    start_time = time.monotonic()
    reason = "passes_complete"
    logs = (args.output_dir / "metrics.jsonl").open("a") if rank == 0 else None
    try:
        while progress["pass_index"] < args.passes:
            epoch = progress["pass_index"]
            groups = all_groups[epoch]
            cursor = progress["next_update_in_pass"]
            if not 0 <= cursor < len(groups):
                raise ValueError("Resume cursor outside deterministic optimizer schedule")
            target_groups = groups[cursor]
            should_stop = stopped or (args.max_updates is not None and progress["optimizer_updates"] >= args.max_updates)
            if reduce_scalar(int(should_stop), dist.ReduceOp.MAX):
                reason = "interrupted" if stopped else "max_updates"
                break
            micros = local_microbatches(target_groups, rank=rank, world_size=world_size, microbatch=args.microbatch)
            real_rows = [row for batch in micros for row in batch]
            local_frames = sum(supervision_units(readers[row.target_dataset], row.target_episode, objective=args.action_objective) for row in real_rows)
            global_frames = reduce_scalar(local_frames)
            if global_frames <= 0:
                raise ValueError("No effective target frames in optimizer group")
            microsteps = reduce_scalar(len(micros), dist.ReduceOp.MAX)
            lr = learning_rate(progress["optimizer_updates"], total_updates, args.lr, args.lr_floor)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            weighted_sum = 0.0
            trace_sum = 0.0
            padded_tokens = 0
            for microstep in range(microsteps):
                real = microstep < len(micros)
                # Tail ranks still execute the same DDP collective schedule.
                # A valid duplicate sequence has ZERO external loss weight and
                # contributes no exposure counters; it is not extra training data.
                rows = micros[microstep] if real else [target_groups[0][0]]
                frames = sum(supervision_units(readers[row.target_dataset], row.target_episode, objective=args.action_objective) for row in rows) if real else 0
                lengths = [sum(readers[role].length(episode) for role, episode in row.support_keys) + readers[row.target_dataset].length(row.target_episode) for row in rows]
                maximum = reduce_scalar(max(lengths), dist.ReduceOp.MAX)
                bucket = min(args.context, math.ceil(maximum / 32) * 32)
                batch = build_batch(rows, readers, preprocessor, device,
                                    padded_length=bucket, chunk_steps=args.preprocess_chunk_steps,
                                    feature_cache=core.vision_feature_cache, sparse_source=sparse_source,
                                    action_objective=args.action_objective,
                                    vision_only_support=args.vision_only_support, trace_labels=trace_labels,
                                    input_ablation=args.input_ablation)
                sync = model.no_sync() if world_size > 1 and microstep < microsteps - 1 else nullcontext()
                with sync, torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, parts = model(batch)
                    if reduce_scalar(int(torch.isfinite(loss.detach()).item()), dist.ReduceOp.MIN) != 1:
                        raise FloatingPointError("Nonfinite loss; optimizer/cursor not advanced")
                    # DDP averages gradients across ranks. This factor produces
                    # the mean across ALL real targets in this optimizer group,
                    # irrespective of rank lengths and accumulation count.
                    scaled_loss = loss * (world_size * frames / global_frames)
                    scaled_loss.backward()
                weighted_sum += float(loss.detach()) * frames
                if trace_labels is not None:
                    trace_sum += float(parts["visual_trace_loss"].detach()) * frames
                if real:
                    padded_tokens += 2 * (len(rows) * bucket - sum(lengths))
                del batch, loss, scaled_loss
            grad_norm = torch.nn.utils.clip_grad_norm_(core.parameters(), args.clip_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            # Global exposure accounting follows real canonical rows only.
            global_rows = [row for group in target_groups for row in group]
            for row in global_rows:
                progress["target_frames"][row.mode] += readers[row.target_dataset].length(row.target_episode)
                progress["target_frames_20hz"][row.mode] += readers[row.target_dataset].source_length(row.target_episode)
                for role, episode in row.support_keys:
                    progress["support_frames"] += readers[role].length(episode)
                    progress["support_frames_20hz"] += readers[role].source_length(episode)
            progress["sequence_exposures"] += len(global_rows)
            progress["optimizer_updates"] += 1
            progress["next_update_in_pass"] += 1
            completed_pass = progress["next_update_in_pass"] == len(groups)
            if completed_pass:
                progress["pass_index"] += 1
                progress["next_update_in_pass"] = 0
            metric = torch.tensor(weighted_sum, dtype=torch.float64, device=device)
            trace_metric = torch.tensor(trace_sum, dtype=torch.float64, device=device)
            if world_size > 1:
                dist.all_reduce(metric)
                dist.all_reduce(trace_metric)
            global_padding = reduce_scalar(padded_tokens)
            if rank == 0:
                record = {"optimizer_updates": progress["optimizer_updates"], "completed_passes": progress["pass_index"],
                          "next_update_in_pass": progress["next_update_in_pass"],
                          "loss": float(metric.item()) / global_frames, "supervised_action_vectors": global_frames,
                          "lr": lr, "grad_norm_before_clip": float(grad_norm), "suffix_padding_tokens": global_padding,
                          "elapsed_seconds": time.monotonic() - start_time,
                          "max_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)}
                if trace_labels is not None:
                    record["visual_trace_loss"] = float(trace_metric.item()) / global_frames
                if core.vision_feature_cache is not None:
                    record["vision_cache_rank0"] = core.vision_feature_cache.stats()
                if sparse_source is not None:
                    record["sparse_source_rank0"] = sparse_source.stats()
                logs.write(json.dumps(record, allow_nan=False) + "\n")
                logs.flush()
                if progress["optimizer_updates"] <= 3 or progress["optimizer_updates"] % 10 == 0 or completed_pass:
                    print(json.dumps(record, sort_keys=True), flush=True)
            if progress["optimizer_updates"] % args.save_every == 0 or completed_pass:
                publish(latest)
            if completed_pass and progress["pass_index"] in args.save_passes:
                if rank == 0:
                    publish_checkpoint_alias(latest, args.output_dir / f"pass_{progress['pass_index']:02d}.pt")
                if world_size > 1:
                    dist.barrier()
        if last_saved_update != progress["optimizer_updates"]:
            publish(latest)
        if core.vision_feature_cache is not None:
            atomic_json(args.output_dir / f"vision_cache_rank{rank}.json", core.vision_feature_cache.stats())
        if sparse_source is not None:
            atomic_json(args.output_dir / f"sparse_source_rank{rank}.json", sparse_source.stats())
        if rank == 0:
            atomic_json(args.output_dir / "run_status.json", {
                "status": "complete" if progress["pass_index"] == args.passes else "stopped",
                "reason": reason, "progress": progress, "checkpoint_sha256": file_sha256(latest),
                "elapsed_seconds": time.monotonic() - start_time,
            })
    except BaseException as error:
        if rank == 0:
            atomic_json(args.output_dir / "failure.json", {"type": type(error).__name__, "message": str(error), "progress": progress})
        raise
    finally:
        if logs is not None:
            logs.close()
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
