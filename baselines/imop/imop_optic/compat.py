"""Import upstream IMOP (third_party/imop) unchanged under PyTorch 2, without RLBench, PyTorch3D or Open3D-ML.

IMOP pins PyTorch 1.13 (no kernels for current GPUs such as the H20) and builds Open3D-ML and PyTorch3D from source.
Its network code uses three operators from them, provided here with the same signatures and outputs:

  pytorch3d.ops.knn_points(p1, p2, lengths1, lengths2, K)        geometry_lib.knn
  pytorch3d.ops.sample_farthest_points(points, lengths, K)       geometry_lib.fps_by_sizes
  open3d.ml.torch.ops.voxel_pooling(points, feats, voxel_size,   (data.RLBenchDataset.voxel_subsample; the clouds
      position_fn='center', feature_fn='nearest_neighbor')        are pooled with voxel_pool below)

(squared distances, -1 padding, first sample at point 0 as PyTorch3D's default). tests/test_compat.py checks them
against brute force. IMOP's data.py also imports RLBench / PyRep helpers that only its RLBench loader uses, and
utils/vis.py imports ipyvolume; those modules are stubbed so that IMOP's pair dataset, collator, networks and geometry
helpers import unchanged. Call install() before importing any IMOP module.
"""
from __future__ import annotations

import sys
import types
from collections import namedtuple
from pathlib import Path

import numpy as np

UPSTREAM_COMMIT = "ca23524"   # third_party/imop
_KNN = namedtuple("KNN", ["dists", "idx", "knn"])


def knn_points(p1, p2, lengths1=None, lengths2=None, K=1, **_):
    """PyTorch3D knn_points: (B,N,3),(B,M,3) -> squared dists (B,N,K), idx (B,N,K). Invalid base points never win;
    query rows past lengths1 and neighbours past lengths2 are filled like PyTorch3D (0 / index 0 is fine: the caller
    overwrites them with -1 / 1e10)."""
    import torch
    B, N, _ = p1.shape
    M = p2.shape[1]
    if lengths2 is None:
        lengths2 = torch.full((B,), M, dtype=torch.long, device=p1.device)
    k = min(K, M)
    dists = torch.zeros(B, N, K, dtype=p1.dtype, device=p1.device)
    idx = torch.zeros(B, N, K, dtype=torch.long, device=p1.device)
    valid = torch.arange(M, device=p1.device)[None] < lengths2.to(p1.device)[:, None]          # (B, M)
    step = max(1, int(2 ** 26 // max(1, B * M)))                                                # bound memory
    for s in range(0, N, step):
        q = p1[:, s:s + step]
        d = (q[:, :, None, :] - p2[:, None, :, :]).pow(2).sum(-1)                               # (B, n, M)
        d = d.masked_fill(~valid[:, None, :], float("inf"))
        dv, iv = torch.topk(d, k, dim=-1, largest=False)
        dists[:, s:s + step, :k] = torch.nan_to_num(dv, posinf=0.0)
        idx[:, s:s + step, :k] = iv
    return _KNN(dists, idx, None)


def _fps_loop(points, lengths, K, random_start_point=False):
    """Reference farthest point sampling (one torch op per sample; slow, used by the tests only)."""
    import torch
    B, N, _ = points.shape
    dev = points.device
    max_k = int(K.max()) if B else 0
    idx = torch.full((B, max_k), -1, dtype=torch.long, device=dev)
    for b in range(B):
        n, k = int(lengths[b]), min(int(K[b]), int(lengths[b]))
        if n == 0 or k == 0:
            continue
        x = points[b, :n]
        sel = torch.empty(k, dtype=torch.long, device=dev)
        far = torch.randint(n, (1,), device=dev).squeeze() if random_start_point else torch.tensor(0, device=dev)
        dist = torch.full((n,), float("inf"), dtype=x.dtype, device=dev)
        for i in range(k):
            sel[i] = far
            dist = torch.minimum(dist, (x - x[far]).pow(2).sum(-1))
            far = torch.argmax(dist)
        idx[b, :k] = sel
    return idx


def sample_farthest_points(points, lengths=None, K=1, random_start_point=False, **_):
    """PyTorch3D sample_farthest_points: (B,N,3), lengths (B,), K int or (B,) -> points (B,maxK,3), idx (B,maxK);
    samples past K_i are 0 / -1. Starts at point 0 (PyTorch3D default random_start_point=False). Uses torch_cluster's
    compiled FPS (CPU or CUDA, same algorithm: greedy farthest point from the first point), asking for exactly K_i
    points per example via ratio (K_i - 0.5) / n_i; upstream calls it on CPU (fps_by_sizes force_cpu=True)."""
    import os
    import torch
    from torch_cluster import fps
    home = points.device
    if home.type == "cpu" and torch.cuda.is_available() and os.environ.get("IMOP_FPS_ON_GPU", "1") == "1":
        # upstream moves FPS to the CPU (PyTorch3D's C++ kernel); the CUDA kernel gives the same samples and keeps
        # the training step from waiting on a single CPU thread
        g, i = sample_farthest_points(points.cuda(), None if lengths is None else lengths.cuda(),
                                      K.cuda() if torch.is_tensor(K) else K, random_start_point)
        return g.to(home), i.to(home)
    B, N, _ = points.shape
    dev = points.device
    if lengths is None:
        lengths = torch.full((B,), N, dtype=torch.long, device=dev)
    if not torch.is_tensor(K):
        K = torch.full((B,), int(K), dtype=torch.long, device=dev)
    K = K.to(dev).long()
    lengths = lengths.to(dev).long()
    max_k = int(K.max()) if B else 0
    idx = torch.full((B, max_k), -1, dtype=torch.long, device=dev)
    k = torch.minimum(K, lengths)
    use = (lengths > 0) & (k > 0)
    if bool(use.any()):
        bs = torch.nonzero(use).flatten()
        n_b, k_b = lengths[bs], k[bs]
        mask = torch.arange(N, device=dev)[None] < n_b[:, None]
        src = points[bs][mask]                                                   # (sum n, 3), example-major
        ptr = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.cumsum(n_b, 0)])
        ratio = ((k_b.double() - 0.5) / n_b.double()).clamp(max=1.0).to(points.dtype if points.is_floating_point()
                                                                         else torch.float32)
        sel = fps(src, ptr=ptr, ratio=ratio, random_start=random_start_point)    # global indices, per example
        owner = torch.searchsorted(ptr, sel, right=True) - 1
        local = sel - ptr[owner]
        start = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.cumsum(torch.bincount(
            owner, minlength=len(bs)), 0)[:-1]])
        col = torch.arange(len(sel), device=dev) - start[owner]
        if not bool((torch.bincount(owner, minlength=len(bs)) == k_b).all()):
            raise RuntimeError("torch_cluster.fps returned a different sample count than requested")
        idx[bs[owner], col] = local
    gathered = torch.zeros(B, max_k, 3, dtype=points.dtype, device=dev)
    ok = idx >= 0
    gathered[ok] = points[torch.arange(B, device=dev)[:, None].expand_as(idx)[ok], idx[ok]]
    return gathered, idx


def voxel_pool(points: np.ndarray, feats: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """Open3D-ML voxel_pooling(position_fn='center', feature_fn='nearest_neighbor'): one point per occupied voxel at
    the voxel centre, carrying the features of the input point nearest to that centre."""
    if len(points) == 0:
        return points.reshape(0, 3), feats.reshape(0, feats.shape[-1] if feats.ndim > 1 else 0)
    cell = np.floor(points / voxel).astype(np.int64)
    centre = (cell + 0.5) * voxel
    d = ((points - centre) ** 2).sum(1)
    _, inverse = np.unique(cell, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.lexsort((d, inverse))                   # by voxel, nearest first
    first = order[np.r_[True, inverse[order][1:] != inverse[order][:-1]]]
    return centre[first], feats[first]


def _voxel_pooling_torch(points, feats, voxel_size, position_fn="center", feature_fn="nearest_neighbor", **_):
    import torch
    assert position_fn == "center" and feature_fn == "nearest_neighbor"
    p, f = voxel_pool(points.numpy(), feats.numpy(), float(voxel_size))
    out = types.SimpleNamespace(pooled_positions=torch.from_numpy(p), pooled_features=torch.from_numpy(f))
    return out.pooled_positions, out.pooled_features


def _module(name: str, **attrs) -> types.ModuleType:
    m = sys.modules.get(name) or types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def _unavailable(*_, **__):
    raise RuntimeError("IMOP's RLBench loader is not used on OPTIC")


def install(upstream: Path | str | None = None) -> None:
    """Register the shims and put the upstream checkout on sys.path (idempotent)."""
    if "pytorch3d.ops" not in sys.modules or not hasattr(sys.modules["pytorch3d.ops"], "knn_points"):
        ops = _module("pytorch3d.ops", knn_points=knn_points, sample_farthest_points=sample_farthest_points)
        _module("pytorch3d", ops=ops)
    import open3d  # noqa: F401  (the real package: upstream utils/icp.py needs it)
    ml_ops = _module("open3d.ml.torch.ops", voxel_pooling=_voxel_pooling_torch)
    ml_torch = _module("open3d.ml.torch", ops=ml_ops)
    _module("open3d.ml", torch=ml_torch)
    _module("rlbench")
    _module("rlbench.backend")
    _module("rlbench.backend.utils", image_to_float_array=_unavailable, task_file_to_task_class=_unavailable)
    _module("rlbench.backend.const", DEPTH_SCALE=2 ** 24 - 1)
    _module("pyrep")
    _module("pyrep.objects", VisionSensor=types.SimpleNamespace(pointcloud_from_depth_and_camera_params=_unavailable))
    if "ipyvolume" not in sys.modules:
        try:
            import ipyvolume  # noqa: F401
        except ImportError:
            _module("ipyvolume")
    if upstream is not None:
        path = str(Path(upstream).resolve())
        if path not in sys.path:
            sys.path.insert(0, path)


def upstream_modules(upstream: Path | str):
    """(network, data, geometry_lib, utils.icp) of the IMOP checkout, imported unchanged."""
    install(upstream)
    import data as dlib            # noqa: E402  upstream data.py (pair dataset, collator)
    import geometry_lib as glib    # noqa: E402
    import network                 # noqa: E402
    import utils.icp as icplib     # noqa: E402
    return network, dlib, glib, icplib
