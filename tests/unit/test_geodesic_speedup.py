"""Regression: the scipy sparse-graph geodesic BFS is EXACTLY the deque BFS.

This is a throughput fix only (official_rl training needs thousands of real
environment steps).  Any numerical disagreement must fail the suite so the
fast path can never silently change a geometry metric, guard verdict or
resistance ranking.
"""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.official3d import multires3d as MR


def _random_case(rng, shape, density, seed_count=3):
    m = rng.random(shape) < density
    idx = np.argwhere(m)
    if idx.size == 0:
        m[0, 0, 0] = True
        idx = np.argwhere(m)
    picks = rng.choice(len(idx), size=min(seed_count, len(idx)), replace=False)
    seed = np.zeros(shape, bool)
    for p in picks:
        seed[tuple(idx[p])] = True
    return m, seed


@pytest.mark.parametrize("density", [0.15, 0.45, 0.8, 1.0])
def test_sparse_bfs_matches_reference_random(density):
    rng = np.random.default_rng(20261124 + int(density * 100))
    for _ in range(6):
        m, seed = _random_case(rng, (9, 8, 11), density)
        ref = MR._geodesic_distance_reference(m, seed)
        fast = MR._geodesic_distance_sparse(m, seed)
        assert np.array_equal(ref, fast), "fast BFS changed a distance"
        assert ref.dtype == fast.dtype


def test_sparse_bfs_empty_seed_and_empty_mask():
    shape = (7, 6, 8)
    empty = np.zeros(shape, bool)
    seed = np.zeros(shape, bool)
    seed[0, 0, 0] = True
    for m in (empty, np.ones(shape, bool)):
        ref = MR._geodesic_distance_reference(m, seed)
        fast = MR._geodesic_distance_sparse(m, seed)
        assert np.array_equal(ref, fast)
    if m.any():
        assert int(fast[0, 0, 0]) == 0
    assert int(MR._geodesic_distance_sparse(empty, seed).max()) == -1


def test_sparse_bfs_unreachable_component_stays_minus_one():
    m = np.zeros((6, 6, 6), bool)
    m[0, 0, 0] = True
    m[5, 5, 5] = True          # isolated solid cell, unreachable from seed
    seed = np.zeros((6, 6, 6), bool)
    seed[0, 0, 0] = True
    ref = MR._geodesic_distance_reference(m, seed)
    fast = MR._geodesic_distance_sparse(m, seed)
    assert np.array_equal(ref, fast)
    assert int(fast[5, 5, 5]) == -1


def test_public_dispatch_is_exact_on_large_mask():
    """A >50k-cell mask must take the fast path and still equal the reference."""
    rng = np.random.default_rng(7)
    m = rng.random((30, 30, 60)) < 0.35     # 54 000 cells -> fast path
    seed = np.zeros_like(m)
    seed[:, :, 0] = True
    ref = MR._geodesic_distance_reference(m, seed)
    out = MR.geodesic_distance(m, seed)
    assert np.array_equal(ref, out)
    assert int(out[seed & m].min()) == 0
