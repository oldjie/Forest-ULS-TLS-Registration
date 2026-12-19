from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

from .geometry import transform, weighted_rigid


@dataclass(frozen=True)
class FieldConfig:
    voxel: float = 0.1
    query_half: float = 3.0
    search: float = 1.0
    block_spacing: float = 5.0
    maximum_blocks: int = 72
    minimum_query: int = 80
    minimum_reference: int = 200
    hypotheses: int = 3
    peak_separation: float = 0.25
    consensus_gate: float = 0.16
    trials: int = 512


def occupancy(points, origin, shape, resolution):
    ij = np.floor((points - origin) / resolution).astype(int)
    good = np.all((ij >= 0) & (ij < shape), axis=1)
    ij = ij[good]
    a = np.zeros((shape,) * 3, dtype=np.float32)
    a[ij[:, 0], ij[:, 1], ij[:, 2]] = 1.0
    return a


def patch_hypotheses(reference, query, anchor, cfg=None):
    cfg = cfg or FieldConfig()
    r = cfg.voxel
    half = cfg.query_half + cfg.search + 0.2
    shape = 2 * int(np.ceil(half / r))
    origin = anchor - 0.5 * shape * r
    ref = occupancy(reference, origin, shape, r)
    qry = occupancy(query, origin, shape, r)
    if min(ref.sum(), qry.sum()) < 10:
        return []
    # Every query voxel contributes equally. A shift-dependent Bernoulli
    # background removes the reward for merely entering a denser TLS region.
    mask = np.zeros_like(qry)
    # Cubical query support is fixed before seeing any correlation residual.
    coordinates = [origin[k] + (np.arange(shape) + 0.5) * r for k in range(3)]
    keep = [np.abs(c - anchor[k]) <= cfg.query_half for k, c in enumerate(coordinates)]
    mask[np.ix_(*[np.flatnonzero(k) for k in keep])] = 1.0
    qry *= mask
    nq = float(qry.sum())
    nm = float(mask.sum())
    if nq < 10:
        return []
    cross = fftconvolve(ref, qry[::-1, ::-1, ::-1], mode="full")
    density = fftconvolve(ref, mask[::-1, ::-1, ::-1], mode="full") / nm
    span = int(np.floor(cfg.search / r))
    center = shape - 1
    sl = tuple(slice(center - span, center + span + 1) for _ in range(3))
    p = np.clip(density[sl], 1e-6, 1 - 1e-6)
    matches = np.maximum(0, cross[sl])
    score = (matches - nq * p) / np.sqrt(np.maximum(1.0, nq * p * (1 - p)))
    # Search actual local maxima. Scanning every empty-grid bin before NMS
    # wastes quadratic time and manufactures arbitrary sidelobe hypotheses.
    eligible = (
        (score == maximum_filter(score, size=3, mode="constant", cval=-np.inf))
        & (matches >= 9.5)
        & (score > 3.0)
    )
    for k in range(3):
        sl0 = [slice(None)] * 3
        sl0[k] = 0
        eligible[tuple(sl0)] = False
        sl1 = [slice(None)] * 3
        sl1[k] = -1
        eligible[tuple(sl1)] = False
    ids = np.flatnonzero(eligible.ravel())
    order = ids[np.argsort(-score.ravel()[ids])]
    chosen = []
    output = []
    for flat in order:
        idx = np.array(np.unravel_index(flat, score.shape))
        lag = (idx - span) * r
        if any(np.linalg.norm(lag - a) < cfg.peak_separation for a in chosen):
            continue
        if np.any(idx == 0) or np.any(idx == np.array(score.shape) - 1):
            continue
        chosen.append(lag)
        # Separable quadratic sub-voxel peak estimate; never extrapolate >1/2 bin.
        sub = np.zeros(3)
        curvature = []
        for k in range(3):
            left = idx.copy()
            left[k] -= 1
            right = idx.copy()
            right[k] += 1
            a, b, c = (
                float(score[tuple(left)]),
                float(score[tuple(idx)]),
                float(score[tuple(right)]),
            )
            second = a - 2 * b + c
            curvature.append(max(0.0, -second))
            if second < 0:
                sub[k] = np.clip(0.5 * (a - c) / second, -0.5, 0.5)
        integer = idx - span
        # Correlation lag L matches reference[x+L] to query[x]. The source
        # centroid of shared occupied cells is the appropriate rigid anchor.
        qidx = np.argwhere(qry > 0)
        ridx = qidx + integer
        valid = np.all((ridx >= 0) & (ridx < shape), axis=1)
        qidx, ridx = qidx[valid], ridx[valid]
        both = ref[ridx[:, 0], ridx[:, 1], ridx[:, 2]] > 0
        if both.sum() < 10:
            continue
        source_center = origin + (ridx[both].mean(0) + 0.5) * r
        displacement = -(integer + sub) * r
        output.append(
            dict(
                source=source_center,
                target=source_center + displacement,
                displacement=displacement,
                score=float(score[tuple(idx)]),
                shared_voxels=int(both.sum()),
                query_voxels=int(nq),
                directional_support=float(both.sum() / nq),
                curvature=curvature,
            )
        )
        if len(output) >= cfg.hypotheses:
            break
    return output


def select_blocks(reference, query, cfg):
    cells, inv, counts = np.unique(
        np.floor(query / cfg.block_spacing).astype(int),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    centers = np.column_stack(
        [np.bincount(inv, weights=query[:, k]) / counts for k in range(3)]
    )
    choices = np.flatnonzero(counts >= cfg.minimum_query)
    if len(choices) > cfg.maximum_blocks:
        picked = [int(choices[np.argmax(counts[choices])])]
        while len(picked) < cfg.maximum_blocks:
            d = np.min(
                np.sum((centers[choices, None] - centers[picked]) ** 2, axis=2), axis=1
            )
            picked.append(int(choices[np.argmax(d)]))
        choices = np.array(picked)
    return centers[choices]


def rigid_consensus(blocks, cfg=None):
    cfg = cfg or FieldConfig()
    rng = np.random.default_rng(7351)
    if len(blocks) < 8:
        raise ValueError("Insufficient independently observed blocks")
    s = np.array([b[0]["source"] for b in blocks])
    targets = np.array([[h["target"] for h in b] for b in blocks])
    scores = np.array([[h["score"] for h in b] for b in blocks])
    quality = np.clip(scores[:, 0] / max(1.0, np.median(scores[:, 0])), 0.2, 3.0)
    # Remove translational ambiguity by retaining each block's actual shared
    # centroid per candidate, not assuming all peaks have the same anchor.
    sources = np.array([[h["source"] for h in b] for b in blocks])

    def assign(T):
        err = np.linalg.norm(
            transform(sources.reshape(-1, 3), T).reshape(sources.shape) - targets,
            axis=2,
        )
        chosen = np.argmin(err, axis=1)
        residual = err[np.arange(len(s)), chosen]
        reward = np.exp(-0.5 * (residual / (cfg.consensus_gate * 0.6)) ** 2)
        return chosen, residual, float(np.sum(quality * reward) / quality.sum())

    candidates = [np.eye(4)]
    for _ in range(cfg.trials):
        ids = rng.choice(len(s), 3, replace=False)
        k = rng.integers(0, targets.shape[1], 3)
        if (
            np.linalg.norm(
                np.cross(
                    sources[ids[1], k[1]] - sources[ids[0], k[0]],
                    sources[ids[2], k[2]] - sources[ids[0], k[0]],
                )
            )
            < 2.0
        ):
            continue
        candidates.append(weighted_rigid(sources[ids, k], targets[ids, k], np.ones(3)))
    trials = []
    for initial in candidates:
        T = initial
        for scale in [0.3, 0.16, 0.08]:
            for _ in range(15):
                chosen, residual, _ = assign(T)
                q = quality / (1 + (residual / scale) ** 2) ** 2
                ss = sources[np.arange(len(s)), chosen]
                tt = targets[np.arange(len(s)), chosen]
                proposal = weighted_rigid(ss, tt, q)
                if np.max(np.abs(proposal - T)) < 1e-6:
                    T = proposal
                    break
                T = proposal
        chosen, residual, score = assign(T)
        trials.append(
            dict(
                T=T,
                score=score,
                matched_blocks=int(np.sum(residual < cfg.consensus_gate)),
                residual=residual,
                chosen=chosen,
            )
        )
    trials.sort(key=lambda d: -d["score"])
    return trials[0], trials[:12]


def correct(source, target, T):
    """Vote for a left-multiplicative correction in the target frame."""
    from scipy.spatial import cKDTree

    cfg = FieldConfig()
    ref = transform(source, T)
    rt, qt = cKDTree(ref), cKDTree(target)
    blocks = []
    for anchor in select_blocks(ref, target, cfg):
        radius = cfg.query_half + cfg.search + 0.2
        ids = rt.query_ball_point(anchor, radius, p=np.inf)
        if len(ids) < cfg.minimum_reference:
            continue
        query = target[qt.query_ball_point(anchor, radius, p=np.inf)]
        peaks = patch_hypotheses(ref[ids], query, anchor, cfg)
        if len(peaks) == cfg.hypotheses:
            blocks.append(peaks)
    if len(blocks) < 8:
        return T
    best, _ = rigid_consensus(blocks, cfg)
    return best["T"] @ T if best["matched_blocks"] >= max(8, len(blocks) / 2) else T
