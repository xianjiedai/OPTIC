"""The PyTorch3D / Open3D-ML operators of imop_optic.compat against brute force."""
from __future__ import annotations

import numpy as np
import torch

from imop_optic import compat


def test_knn_points_matches_brute_force() -> None:
    g = torch.Generator().manual_seed(0)
    p1, p2 = torch.rand(2, 50, 3, generator=g), torch.rand(2, 70, 3, generator=g)
    lengths2 = torch.tensor([70, 40])
    out = compat.knn_points(p1, p2, lengths2=lengths2, K=4)
    for b in range(2):
        d = ((p1[b, :, None] - p2[b, None, :int(lengths2[b])]) ** 2).sum(-1)
        dist, idx = torch.topk(d, 4, largest=False)
        assert torch.equal(out.idx[b], idx)
        assert torch.allclose(out.dists[b], dist)


def test_sample_farthest_points_matches_the_reference_loop(monkeypatch) -> None:
    monkeypatch.setenv("IMOP_FPS_ON_GPU", "0")
    g = torch.Generator().manual_seed(1)
    points = torch.rand(3, 200, 3, generator=g, dtype=torch.float64)
    lengths, K = torch.tensor([200, 150, 30]), torch.tensor([20, 25, 40])
    gathered, idx = compat.sample_farthest_points(points, lengths, K)
    reference = compat._fps_loop(points, lengths, K)
    assert torch.equal(idx, reference)
    assert idx[2, 30:].eq(-1).all() and idx[:, 0].eq(0).all()
    assert torch.equal(gathered[0, :20], points[0, idx[0, :20]]) and gathered[0, 20:].eq(0).all()


def test_voxel_pool_keeps_the_point_nearest_each_voxel_centre() -> None:
    rng = np.random.default_rng(2)
    points = rng.uniform(0, 0.03, (400, 3))
    feats = rng.normal(size=(400, 4))
    pooled, chosen = compat.voxel_pool(points, feats, 0.01)
    cells = {}
    for p, f in zip(points, feats):
        cell = tuple(np.floor(p / 0.01).astype(int))
        centre = (np.array(cell) + 0.5) * 0.01
        d = ((p - centre) ** 2).sum()
        if cell not in cells or d < cells[cell][0]:
            cells[cell] = (d, centre, f)
    assert len(pooled) == len(cells)
    for p, f in zip(pooled, chosen):
        _, centre, best = cells[tuple(np.floor(p / 0.01).astype(int))]
        assert np.allclose(p, centre) and np.array_equal(f, best)
