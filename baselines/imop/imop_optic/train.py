"""Train one IMOP network on one OPTIC suite: IMOP's training loop (train.py main_single) on the OPTIC pair dataset.

As IMOP: AdamW with lr = config lr x batch size, 2,000 warmup steps then cosine to lr/100 over epochs x
num_transitions_per_epoch / bs steps, gradient clipping from grad_clip_after on, loss = the sum of the loss terms, a
checkpoint every save_freq steps and at the end (last.pth). The three configurations
(third_party/imop/configs/train_{invariant_region,region_match,region_match_fine}.yaml) are read from the IMOP
checkout, so batch size, length, augmentation and correspondence settings are IMOP's.

A model of one rule is three networks: invariant_region (trained once per suite; it sees one demonstration at a time
and samples them from the object pairs), region_match_<rule> and region_match_fine_<rule> (trained on the rule's
pairs).

Usage:
  python -m imop_optic.train --clouds DATA/baselines/imop/suiteN --prepared runs/imop/data/suiteN
        --network {invariant_region,region_match,region_match_fine} --condition {match,object,location} --out RUN
        [--imop third_party/imop] [--device cuda] [--seed 0] [--workers 8] [--max-steps N]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clouds", type=Path, required=True, help="DATA/baselines/imop/suiteN")
    p.add_argument("--prepared", type=Path, required=True, help="imop_optic.prepare output of the suite")
    p.add_argument("--network", choices=("invariant_region", "region_match", "region_match_fine"), required=True)
    p.add_argument("--condition", choices=("match", "object", "location"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--imop", type=Path, default=ROOT / "third_party/imop", help="IMOP checkout")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=None, help="data loader processes (default: IMOP's num_workers, 8)")
    p.add_argument("--max-steps", type=int, default=None, help="stop after N updates (checks only)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if (a.out / "done.json").exists():
        p.error(f"{a.out} is a finished run")

    from imop_optic.compat import upstream_modules
    network, dlib, _, _ = upstream_modules(a.imop)
    import numpy as np
    import random
    import torch
    from omegaconf import OmegaConf
    from runstats import Statistics
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader
    from utils.ckpt import compute_grad_norm
    from utils.object import detach, to_item
    from utils.optim import GradualWarmupScheduler
    from imop_optic.dataset import pair_dataset

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    cfg = OmegaConf.load(a.imop / "configs" / f"train_{a.network}.yaml")
    a.out.mkdir(parents=True, exist_ok=True)
    log_file = (a.out / "log.txt").open("a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        print(msg, file=log_file, flush=True)

    device = torch.device(a.device)
    bs = int(cfg.train.bs)
    lr = float(cfg.train.lr) * bs                                    # IMOP: lr x (world size x bs), one GPU
    total_samples = int(cfg.train.num_transitions_per_epoch) * int(cfg.train.epochs)
    cos_steps = int(cfg.train.epochs) * int(cfg.train.num_transitions_per_epoch) // bs
    model_cls = {"invariant_region": network.InvariantRegionNetwork, "region_match": network.RegionMatchingNetwork,
                 "region_match_fine": network.RegionMatchingNetwork_fine}[a.network]
    kwargs = {k: v for k, v in OmegaConf.to_container(cfg.model).items() if k != "type"}
    model = model_cls(**kwargs).train().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    after = CosineAnnealingLR(optimizer, T_max=cos_steps, eta_min=lr / 100)
    scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=int(cfg.train.warmup_steps),
                                       after_scheduler=after)
    ds, stats = pair_dataset(a.clouds, a.prepared, a.condition, total_samples, dlib, a.out,
                             use_aug=bool(cfg.data.aug), correspondence=bool(cfg.data.correspondence),
                             align_twice=bool(cfg.data.align_twice), include_T=bool(cfg.data.include_T),
                             noisy_mask=float(cfg.data.noisy_mask))
    workers = int(cfg.train.num_workers) if a.workers is None else a.workers
    config = {"network": a.network, "condition": a.condition, "clouds": str(a.clouds), "prepared": str(a.prepared),
              "imop": str(a.imop), "imop_config": OmegaConf.to_container(cfg), "lr": lr, "cosine_steps": cos_steps,
              "total_samples": total_samples, "pairs": stats, "workers": workers, "seed": a.seed}
    (a.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    log(json.dumps({"pairs": stats, "steps": total_samples // bs}))
    # fork: the workers are CPU-only and inherit the dataset (the pair table and the cloud index)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, pin_memory=device.type == "cuda", num_workers=workers,
                        multiprocessing_context=multiprocessing.get_context("fork") if workers else None,
                        collate_fn=dlib.RLBenchCollator(use_segmap=False), drop_last=False,
                        persistent_workers=False)
    total_steps = len(loader)
    run_stats, t0 = {}, time.time()
    for i, batch in enumerate(loader):
        batch = {k: dlib.to_device(v, device) for k, v in batch.items()}
        result = model(batch)
        loss_dict = result["loss_dict"]
        optimizer.zero_grad(set_to_none=True)
        if "total" not in loss_dict:
            loss_dict["total"] = sum(loss_dict.values())
        loss_dict["total"].backward()
        grad_norm = compute_grad_norm(model)
        if 0 <= int(cfg.train.grad_clip_after) <= i:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip_value.overall))
        optimizer.step()
        scheduler.step()
        loss_dict = {**loss_dict, **result.get("metric_dict", {})}
        for k, v in loss_dict.items():
            run_stats.setdefault(k, Statistics()).push(detach(v))
        last = i == total_steps - 1 or (a.max_steps is not None and i + 1 >= a.max_steps)
        if i % int(cfg.train.log_freq) == 0 or last:
            stat = {k: s.mean() for k, s in run_stats.items()}
            stat.update(lr=scheduler.get_last_lr()[0], grad_norm=to_item(grad_norm))
            log(f"[step:{i:08d} time:{time.time() - t0:.01f}s] "
                + " ".join(f"{k}:{to_item(v):.04f}" for k, v in sorted(stat.items())))
        if (i != 0 and i % int(cfg.train.save_freq) == 0) or last:
            torch.save({"model": model.state_dict(), "step": i, "config": config}, a.out / f"{i:08d}.pth")
            torch.save({"model": model.state_dict(), "step": i, "config": config}, a.out / "last.pth")
            run_stats = {}
        if last:
            break
    (a.out / "done.json").write_text(json.dumps({"steps": i + 1, "seconds": round(time.time() - t0, 1)}) + "\n")


if __name__ == "__main__":
    main()
