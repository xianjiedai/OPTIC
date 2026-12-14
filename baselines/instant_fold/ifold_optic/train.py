"""Train Instant-Fold (one arm, with rotation; ifold_optic.model) on one OPTIC suite and pairing rule, resumable.

Optimization is upstream policy_train.py with upstream's paper config: AdamW lr 1e-4, weight decay 1e-4, gradient
clipping 1.0, linear warmup over the first 5% of epochs then cosine decay to 0 (per epoch, as upstream), EMA of the
weights (upstream EMA, decay 0.999 with its warmup), bf16 autocast on CUDA, batch 64, masked RGB-D (rgb * mask,
depth * mask) for the current frame and the demo keyframes, released encoder (feature projection frozen, merged LoRA
DINOv3), 667 epochs where an epoch is one random frame of every training trajectory (upstream len(dataset) =
trajectories, drop_last False: ceil(n / 64) updates; here each epoch's last batch is filled up by wrapping its
permutation so batches split evenly over GPUs). Epoch e pairs each target with its support supports[t][e % K]
(ifold_optic.dataset). Saved: latest.pt (resume state) every --log-every epochs, ema_epoch<e>.pt (EMA weights, what
the policy uses) every --save-every epochs and at the end, train_log.jsonl.

Seed (--seed, default 0): python / numpy / torch are seeded with seed + rank before the model is built (the weights
of every module not loaded from the released encoder; DDP broadcasts rank 0's), and the seed sets the epoch
permutation of the targets and the frame drawn per sample; the pairing is the same for every seed. config.json and
latest.pt record the seed, and a resume with another seed is refused, so each seed needs its own --out. config.json
also records, for every (re)start, the commit of this code. A resume does not restore the random state.

Unified (--condition unified): one model on both the object and the location pairs of the same targets, with a rule
id per sample (ifold_optic.model mode token: 0 object, 1 location). An epoch is one random frame of every (rule,
trajectory) item, so the unified model sees twice the sequences and makes twice the updates of a single-rule model
over the same 667 epochs (each pair is seen as often as in its single-rule model).

Usage: python -m ifold_optic.train --data STORE/suiteN --condition {match,object,location,unified} --out RUN
           --encoder pretrained_lora.pth [--code third_party/instant_fold] [--epochs 667] [--batch-size 64]
           [--workers 8]
       torchrun --nproc_per_node=N -m ifold_optic.train ...   (DDP: the global batch is split over the GPUs)
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np

UPSTREAM = Path(__file__).resolve().parents[3] / "third_party/instant_fold"


def code_commit() -> dict:
    """Commit of this code: "git" = HEAD of the checkout holding it, with "dirty" = uncommitted changes under
    baselines/instant_fold; None where unknown (not a git checkout)."""
    import subprocess
    here = Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no", "--", str(here.parent)) if head else None
    return {"git": head, "dirty": None if status is None else bool(status)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--condition", choices=("match", "object", "location", "unified"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--code", type=Path, default=UPSTREAM, help="kelthuzadyl/Instant-Fold checkout (9daad24)")
    p.add_argument("--encoder", type=Path, required=True, help="released checkpoints/pretrained_lora.pth")
    p.add_argument("--epochs", type=int, default=667, help="num_epochs of upstream's paper config")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--save-every", type=int, default=250, help="upstream checkpoint_interval")
    p.add_argument("--log-every", type=int, default=10, help="epochs per log row / resume point (upstream val_interval)")
    p.add_argument("--max-updates", type=int, default=0, help="stop after this many updates (smoke tests)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0, help="0 = the recipe; each seed needs its own --out")
    a = p.parse_args()

    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader, Subset
    from ifold_optic.dataset import ExplicitPairDataset, collate
    from ifold_optic.model import build_model, load_pretrained_encoder

    distributed = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank, world = 0, 1
    if distributed:
        cpu = a.device == "cpu"   # gloo on CPU: lets the smoke test exercise DDP without GPUs
        dist.init_process_group("gloo" if cpu else "nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        if cpu:
            device = torch.device("cpu")
        else:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    else:
        device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    main_proc = rank == 0
    if a.batch_size % world:
        raise ValueError(f"batch {a.batch_size} not divisible by {world} GPUs")
    per_gpu = a.batch_size // world

    random.seed(a.seed + rank); np.random.seed(a.seed + rank); torch.manual_seed(a.seed + rank)
    dataset = ExplicitPairDataset(a.data, a.condition, seed=a.seed)
    norm = json.loads((a.data / "norm_stats.json").read_text())
    policy, config = build_model(a.code, device=str(device),
                                  **({"mode_token": True} if a.condition == "unified" else {}))
    policy.set_workspace_normalizer(torch.tensor([norm["traj_min"], norm["traj_max"]], device=device),
                                    torch.tensor([norm["keypose_min"], norm["keypose_max"]], device=device))
    loaded = load_pretrained_encoder(policy, a.encoder, str(device))
    sys_path_code = str(a.code.resolve())
    from instant_fold.training_utils import EMA
    ema_model = deepcopy(policy)
    ema = EMA(decay=0.999)
    params = [q for q in policy.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    n = len(dataset)
    if n == 0:
        raise ValueError(f"No {a.condition} pairs in {a.data}/pairs.json (partial conversion without the supports?)")
    updates_per_epoch = math.ceil(n / a.batch_size)
    total = updates_per_epoch * a.epochs
    warmup = max(1, int(0.05 * a.epochs))   # upstream warmup_cosine_lr, stepped once per epoch (epoch 0 has lr 0)

    def lr_at(update: int) -> float:
        e = update // updates_per_epoch
        if e < warmup:
            return e / warmup
        return 0.5 * (1 + math.cos(math.pi * (e - warmup) / max(1, a.epochs - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    model = torch.nn.parallel.DistributedDataParallel(
        policy, device_ids=[device.index] if device.type == "cuda" else None) if distributed else policy

    a.out.mkdir(parents=True, exist_ok=True)
    start_epoch, step = 0, 0
    latest = a.out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        if int(ck["seed"]) != a.seed:   # never continue (or, if finished, silently skip) another seed's run
            raise ValueError(f"{latest} was trained with seed {ck['seed']}, not --seed {a.seed}: give each seed its "
                             "own --out")
        policy.load_state_dict(ck["model"]); ema_model.load_state_dict(ck["ema_model"])
        optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        ema.step_count, start_epoch, step = ck["ema_step"], ck["epoch"] + 1, ck["step"]
    if main_proc:
        n_all = sum(q.numel() for q in policy.parameters()); n_tr = sum(q.numel() for q in params)
        commit = code_commit()
        starts = []
        if start_epoch:   # a resume keeps the record of the earlier starts
            try:
                starts = list(json.loads((a.out / "config.json").read_text())["training"].get("starts", []))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        starts.append({"start_epoch": start_epoch, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "world_size": world, "code_commit": commit})
        cfg = {"training": {"data": str(a.data.resolve()), "condition": a.condition, "code": sys_path_code,
                        "encoder": str(a.encoder), "encoder_loaded": loaded, "seed": a.seed, "code_commit": commit,
                        "epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr, "world_size": world,
                        "samples_per_epoch": n, "updates_per_epoch": updates_per_epoch, "total_updates": total,
                        "parameters": n_all, "trainable_parameters": n_tr, "starts": starts},
               "model": {k: v for k, v in config.items() if k != "device"}, "norm_stats": norm}
        (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(json.dumps(cfg["training"]), flush=True)
    autocast = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext

    def epoch_keys(e: int) -> np.ndarray:
        perm = np.random.default_rng((a.seed, 7919, e)).permutation(n)
        perm = np.resize(perm, updates_per_epoch * a.batch_size)      # wrap: fill the last batch
        return perm + e * n

    e0 = start_epoch
    while e0 < a.epochs:
        e1 = min(a.epochs, (e0 // a.log_every + 1) * a.log_every)
        keys = np.concatenate([epoch_keys(e) for e in range(e0, e1)]).reshape(-1, a.batch_size)
        shard = keys[:, rank * per_gpu:(rank + 1) * per_gpu].reshape(-1)
        loader = DataLoader(Subset(dataset, shard.tolist()), batch_size=per_gpu, shuffle=False, collate_fn=collate,
                            num_workers=a.workers, pin_memory=device.type == "cuda", drop_last=True,
                            persistent_workers=False, prefetch_factor=2 if a.workers else None)
        model.train()
        sums, nb, t0 = np.zeros(4), 0, time.time()
        for batch in loader:
            g = {k: v.to(device, non_blocking=True) for k, v in batch.items() if hasattr(v, "to")}
            cm, dm = g["curr_mask"].float(), g["demo_mask"].float()
            rgb_c = g["curr_rgb"].float() * cm.unsqueeze(-1); dep_c = g["curr_depth"].float() * cm
            rgb_d = g["demo_rgb"].float() * dm.unsqueeze(-1); dep_d = g["demo_depth"].float() * dm
            with autocast():
                out = model(gt_trajectory=g["gt_trajectory"], trajectory_mask=g["trajectory_mask"],
                            rgb_demo=rgb_d, depth_demo=dep_d, K_demo=g["K"], demo_states=g["demo_states"],
                            rgb_curr=rgb_c, depth_curr=dep_c, K_curr=g["K"], proprio=g["proprio"],
                            demo_frame_mask=g["demo_frame_mask"], gt_keypose=g["keyframe_target_pose"],
                            mode=g["mode"] if a.condition == "unified" else None)
            loss = out[0]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step(); scheduler.step(); ema.step(policy, ema_model)
            step += 1; nb += 1
            sums += [float(loss.detach()), float(out[1].detach()), float(out[2].detach()), float(out[3].detach())]
            if main_proc and (nb % 100 == 0 or nb == 1):
                print(json.dumps({"epoch": e0 + (nb - 1) // updates_per_epoch, "step": step,
                                  "loss": round(sums[0] / nb, 5), "grad_norm": round(float(gnorm), 3),
                                  "lr": scheduler.get_last_lr()[0], "s_per_update": round((time.time() - t0) / nb, 3)}),
                      flush=True)
            if a.max_updates and step >= a.max_updates:
                break
        last = e1 - 1
        if main_proc:
            row = {"epochs": [e0, last], "updates": nb, "step": step, "loss": sums[0] / max(nb, 1),
                   "pos": sums[1] / max(nb, 1), "grip": sums[2] / max(nb, 1), "keypose": sums[3] / max(nb, 1),
                   "seconds": round(time.time() - t0, 1)}
            with (a.out / "train_log.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            tmp = latest.with_suffix(".tmp")
            torch.save({"model": policy.state_dict(), "ema_model": ema_model.state_dict(),
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "ema_step": ema.step_count, "epoch": last, "step": step, "seed": a.seed}, tmp)
            tmp.replace(latest)
            stop = bool(a.max_updates and step >= a.max_updates)
            if any((e + 1) % a.save_every == 0 for e in range(e0, e1)) or e1 == a.epochs or stop:
                torch.save(ema_model.state_dict(), a.out / f"ema_epoch{e1}.pt")
        if a.max_updates and step >= a.max_updates:
            break
        e0 = e1
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
