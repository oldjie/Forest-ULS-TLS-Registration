"""TLS to ULS registration in locally centered frames."""

import numpy as np

from .lines import LineRefiner, persistent_lines
from .occupancy import correct
from .registration import Validator, bev_candidates, cloud, fpfh_candidates, icp
from .surfel import FieldConfig, SurfelField, estimate_normals, query_population


def register(
    source, target, *, initial=None, fpfh=False, refine=False, occupancy=False
):
    """Return a 4x4 source-to-target matrix in the original coordinate frames."""
    s, t = (np.asarray(p, dtype=float) for p in (source, target))
    for p in (s, t):
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 30 or not np.isfinite(p).all():
            raise ValueError("Expected at least 30 finite XYZ points")
    a, b = s.mean(0), t.mean(0)
    s, t = s - a, t - b
    x, y = [np.asarray(cloud(p, 0.18).points) for p in (s, t)]
    if min(len(x), len(y)) < 30:
        raise ValueError("Insufficient distinct occupied voxels")
    check = Validator(x, y, x, y)
    if initial is None:
        seeds = [np.eye(4), *bev_candidates(x, y)]
        if fpfh:
            seeds.extend(row["T"] for row in fpfh_candidates(x, y))
    else:
        seed = np.array(initial, dtype=float, copy=True)
        R = seed[:3, :3] if seed.shape == (4, 4) else None
        if (
            R is None
            or not np.isfinite(seed).all()
            or not np.allclose(seed[3], [0, 0, 0, 1])
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(R), 1)
        ):
            raise ValueError("Expected a rigid 4x4 initial transform")
        seed[:3, 3] += R @ a - b
        seeds = [seed]
    for voxel, radius, limit in [(0.6, 1.8, 3), (0.3, 0.8, 1), (0.15, 0.35, 1)]:
        sp, tp = [cloud(p, voxel, True) for p in (s, t)]
        proposals = [icp(sp, tp, T, radius) for T in seeds]
        seeds = sorted(
            proposals + seeds, key=lambda T: check.score(T, radius / 2), reverse=True
        )[:limit]
    T = seeds[0]

    def choose(candidate):
        return max([T, candidate], key=lambda pose: check.score(pose, 0.15))

    if refine:
        lines = [persistent_lines(p) for p in (x, y)]
        if all(len(group[0]) >= 30 for group in lines):
            candidate, info = LineRefiner(*lines).run(T)
            if info["valid"]:
                T = choose(candidate)
        cfg = FieldConfig()
        q, _, weights, _ = query_population(t, cfg)
        normals, confidence, area, _ = estimate_normals(s, cfg)
        candidate, info = SurfelField(
            s, normals, confidence, area, q, weights, cfg
        ).run(T)
        if info["converged"]:
            T = choose(candidate)
    if occupancy:
        T = choose(correct(x, y, T))
    result = T.copy()
    result[:3, 3] += b - T[:3, :3] @ a
    return result
