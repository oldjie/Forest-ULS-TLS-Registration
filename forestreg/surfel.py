import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import skew


def left_jacobian_so3(w):
    theta = np.linalg.norm(w)
    W = skew(w)
    if theta < 1e-7:
        return np.eye(3) + (0.5 - theta**2 / 24) * W + (1 / 6 - theta**2 / 120) * W @ W
    return (
        np.eye(3)
        + (1 - np.cos(theta)) / theta**2 * W
        + (theta - np.sin(theta)) / theta**3 * W @ W
    )


@dataclass(frozen=True)
class FieldConfig:
    map_voxel: float = 0.08
    query_voxel: float = 0.10
    query_weight_block: float = 1.0
    maximum_queries: int = 12000
    normal_radius: float = 0.25
    normal_neighbors: int = 32
    normal_minimum_neighbors: int = 6
    normal_planarity_full: float = 0.45
    background: float = 1.0
    neighbors: int = 32
    support_plateau: float = 0.30
    support_radius: float = 0.45
    scales: tuple = ((0.07, 0.20), (0.04, 0.15))
    query_batch: int = 1500
    normal_batch: int = 10000
    workers: int = 2
    iterations: int = 150
    gradient_tolerance: float = 1e-5
    line_search_trials: int = 35


def observed_grid(points, voxel):
    """One actual return nearest each native cell centre; record-order tie break."""
    cell = np.floor(points / voxel).astype(np.int64)
    error = np.sum((points / voxel - cell - 0.5) ** 2, axis=1)
    low = cell.min(0)
    shape = cell.max(0) - low + 1
    c = cell - low
    keys = (c[:, 0] * shape[1] + c[:, 1]) * shape[2] + c[:, 2]
    order = np.lexsort((np.arange(len(points)), error, keys))
    first = np.r_[True, keys[order[1:]] != keys[order[:-1]]]
    ids = order[first]
    return points[ids], ids, cell[ids]


def query_population(points, cfg):
    p, ids, cells = observed_grid(points, cfg.query_voxel)
    total = len(p)
    if len(p) > cfg.maximum_queries:
        u = cells.astype(np.uint64)
        hashed = (
            (u[:, 0] * np.uint64(73856093))
            ^ (u[:, 1] * np.uint64(19349663))
            ^ (u[:, 2] * np.uint64(83492791))
        )
        hashed = (hashed ^ (hashed >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        hashed = (hashed ^ (hashed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        hashed ^= hashed >> np.uint64(31)
        choose = np.argsort(hashed, kind="stable")[: cfg.maximum_queries]
        p, ids = p[choose], ids[choose]
    blocks = np.floor(p / cfg.query_weight_block).astype(np.int64)
    _, inverse, counts = np.unique(
        blocks, axis=0, return_inverse=True, return_counts=True
    )
    w = 1.0 / counts[inverse]
    w /= w.sum()
    return (
        p,
        ids,
        w,
        dict(
            native_10cm_observed_cells=total,
            fixed_queries=len(p),
            occupied_native_weight_blocks=len(counts),
            query_population_pose_used=False,
            query_rule="nearest_cell_center_real_return_per_10cm_native_voxel_then_smallest_fixed_native_cell_hash_up_to_budget",
            weight_rule="equal total weight per occupied native 1m 3D cell; all selected queries retained at every pose",
        ),
    )


def estimate_normals(points, cfg):
    tree = cKDTree(points)
    normals = np.empty_like(points)
    confidence = np.zeros(len(points))
    neighbours = np.zeros(len(points), dtype=np.int32)
    for start in range(0, len(points), cfg.normal_batch):
        p = points[start : start + cfg.normal_batch]
        distance, ids = tree.query(
            p,
            k=min(cfg.normal_neighbors, len(points)),
            distance_upper_bound=cfg.normal_radius,
            workers=cfg.workers,
        )
        if distance.ndim == 1:
            distance, ids = distance[:, None], ids[:, None]
        valid = np.isfinite(distance)
        count = valid.sum(axis=1)
        nearby = points[np.minimum(ids, len(points) - 1)]
        mean = np.sum(nearby * valid[:, :, None], axis=1) / np.maximum(
            count[:, None], 1
        )
        delta = (nearby - mean[:, None]) * valid[:, :, None]
        covariance = np.einsum("nki,nkj->nij", delta, delta) / np.maximum(
            count[:, None, None], 1
        )
        e, v = np.linalg.eigh(covariance)
        planarity = (e[:, 1] - e[:, 0]) / np.maximum(e[:, 2], 1e-12)
        c = np.clip(planarity / cfg.normal_planarity_full, 0.0, 1.0)
        c[count < cfg.normal_minimum_neighbors] = 0.0
        normals[start : start + len(p)] = v[:, :, 0]
        confidence[start : start + len(p)] = c
        neighbours[start : start + len(p)] = count
    # A plane crosses (|nx|+|ny|+|nz|)/h^2 cubic cells per square metre.
    orientation = confidence * np.sum(np.abs(normals), axis=1) + 1 - confidence
    area = cfg.map_voxel**2 / np.maximum(orientation, 1.0)
    return normals, confidence, area, neighbours


def compact_window(distance, plateau, radius):
    u = np.clip((distance - plateau) / (radius - plateau), 0.0, 1.0)
    value = 1 - u**3 * (10 - 15 * u + 6 * u * u)
    derivative = -30 * u * u * (1 - u) ** 2 / (radius - plateau)
    return value, derivative


def chart_pose(initial, y, length):
    T = initial.copy()
    T[:3, :3] = Rotation.from_rotvec(y[:3] / length).as_matrix() @ initial[:3, :3]
    T[:3, 3] = initial[:3, 3] + y[3:]
    return T


class SurfelField:
    def __init__(self, means, normals, confidence, area, queries, weights, cfg=None):
        self.cfg = cfg or FieldConfig()
        self.means = np.asarray(means, dtype=float)
        self.normals = np.asarray(normals, dtype=float)
        self.normals /= np.maximum(np.linalg.norm(self.normals, axis=1)[:, None], 1e-12)
        self.confidence = np.asarray(confidence, dtype=float)
        self.area = np.asarray(area, dtype=float)
        self.queries = np.asarray(queries, dtype=float)
        self.weights = np.asarray(weights, dtype=float).copy()
        self.weights /= self.weights.sum()
        self.tree = cKDTree(self.means)
        self.length = max(
            1.0,
            float(
                np.sqrt(np.mean(np.sum((self.means - self.means.mean(0)) ** 2, axis=1)))
            ),
        )
        if (
            len(self.means) != len(self.area)
            or len(self.queries) != len(self.weights)
            or np.any(self.area <= 0)
            or np.any(self.weights <= 0)
            or self.cfg.background <= 0
        ):
            raise ValueError(
                "Expected nonempty finite native observations and positive mass/background"
            )

    def complete_neighbors(self, native):
        """k32 acceleration with exact completion of the compact-support ball."""
        k = min(self.cfg.neighbors, len(self.means))
        distance, ids = self.tree.query(
            native,
            k=k,
            distance_upper_bound=self.cfg.support_radius,
            workers=self.cfg.workers,
        )
        if distance.ndim == 1:
            distance, ids = distance[:, None], ids[:, None]
        found = np.isfinite(distance)
        overflow = (
            found[:, -1] if k < len(self.means) else np.zeros(len(native), dtype=bool)
        )
        rows, columns = np.where(found & ~overflow[:, None])
        map_ids = ids[rows, columns]
        if overflow.any():
            over_rows = np.flatnonzero(overflow)
            balls = self.tree.query_ball_point(
                native[overflow], self.cfg.support_radius, workers=self.cfg.workers
            )
            counts = np.array([len(b) for b in balls])
            rows = np.r_[rows, np.repeat(over_rows, counts)]
            map_ids = np.r_[map_ids, np.concatenate(balls).astype(np.int64)]
        return rows, map_ids, int(overflow.sum())

    def evaluate(self, T, scale, derivatives=False, details=False):
        sigma_n, sigma_t = scale
        cfg = self.cfg
        total = 0.0
        gradient = np.zeros(6)
        posterior = np.zeros(len(self.queries))
        query_loss = np.empty(len(self.queries))
        neighbour_counts = np.zeros(len(self.queries), dtype=int)
        overflow_total = 0
        for start in range(0, len(self.queries), cfg.query_batch):
            q = self.queries[start : start + cfg.query_batch]
            centered = q - T[:3, 3]
            native = centered @ T[:3, :3]
            rows, ids, overflow = self.complete_neighbors(native)
            overflow_total += overflow
            neighbour_counts[start : start + len(q)] = np.bincount(
                rows, minlength=len(q)
            )
            delta = native[rows] - self.means[ids]
            radius = np.linalg.norm(delta, axis=1)
            n = self.normals[ids]
            nd = np.sum(delta * n, axis=1)
            sn = sigma_t - self.confidence[ids] * (sigma_t - sigma_n)
            inv_t = 1 / sigma_t**2
            anisotropy = 1 / sn**2 - inv_t
            precision_delta = delta * inv_t + (anisotropy * nd)[:, None] * n
            mahalanobis = np.sum(delta * precision_delta, axis=1)
            base = self.area[ids] * np.exp(-0.5 * mahalanobis) / (sn * sigma_t**2)
            window, dw = compact_window(radius, cfg.support_plateau, cfg.support_radius)
            component = base * window
            signal = np.bincount(rows, weights=component, minlength=len(q))
            likelihood = cfg.background + signal
            loss = -np.log(likelihood)
            wq = self.weights[start : start + len(q)]
            total += float(wq @ loss)
            posterior[start : start + len(q)] = signal / likelihood
            query_loss[start : start + len(q)] = loss
            if derivatives:
                component_gradient = base[:, None] * (
                    -window[:, None] * precision_delta
                    + (dw / np.maximum(radius, 1e-12))[:, None] * delta
                )
                signal_gradient = np.column_stack(
                    [
                        np.bincount(
                            rows, weights=component_gradient[:, j], minlength=len(q)
                        )
                        for j in range(3)
                    ]
                )
                point_gradient = -signal_gradient / likelihood[:, None]
                rotated = point_gradient @ T[:3, :3].T
                A = np.column_stack((np.cross(rotated, centered), -rotated))
                gradient += wq @ A
        stats = dict(
            objective=total,
            scale=list(scale),
            fixed_queries=len(self.queries),
            fixed_weight_sum=float(self.weights.sum()),
            background=cfg.background,
            common_support_posterior=float(self.weights @ posterior),
            common_support_weight_above_half=float(self.weights[posterior > 0.5].sum()),
            background_dominated_weight=float(self.weights[posterior < 0.05].sum()),
            mean_complete_neighbors=float(np.mean(neighbour_counts)),
            maximum_complete_neighbors=int(neighbour_counts.max()),
            completed_radius_overflow_queries=overflow_total,
            unmatched_query_cost=float(-np.log(cfg.background)),
            all_queries_retained=True,
            exact_C2_window_gradient=True,
            accuracy_improvement_proven=False,
        )
        auxiliary = (
            dict(posterior=posterior, query_loss=query_loss) if details else None
        )
        return (
            (stats, gradient, auxiliary)
            if derivatives
            else (stats, auxiliary)
            if details
            else stats
        )

    def chart_evaluate(self, initial, y, scale):
        T = chart_pose(initial, y, self.length)
        value, left_gradient, _ = self.evaluate(T, scale, derivatives=True)
        g = left_gradient.copy()
        g[:3] = (
            left_jacobian_so3(y[:3] / self.length).T @ left_gradient[:3] / self.length
        )
        return T, value, g

    def run_scale(self, initial, scale):
        first = self.evaluate(initial, scale)
        history = []
        last = {}
        previous = first["objective"]
        started = time.time()

        def objective(y):
            if "y" not in last or not np.array_equal(y, last["y"]):
                T, value, gradient = self.chart_evaluate(initial, y, scale)
                last.update(y=y.copy(), T=T, value=value, gradient=gradient)
            return last["value"]["objective"], last["gradient"]

        def callback(y):
            nonlocal previous
            value, gradient = objective(y)
            history.append(
                dict(
                    iteration=len(history),
                    before=previous,
                    after=value,
                    gradient_inf=float(np.max(np.abs(gradient))),
                    common_support=last["value"]["common_support_posterior"],
                )
            )
            previous = value

        fit = minimize(
            objective,
            np.zeros(6),
            jac=True,
            method="L-BFGS-B",
            callback=callback,
            options=dict(
                maxiter=self.cfg.iterations,
                maxls=self.cfg.line_search_trials,
                maxcor=12,
                ftol=0.0,
                gtol=self.cfg.gradient_tolerance,
            ),
        )
        objective(fit.x)
        gradient_norm = float(np.max(np.abs(last["gradient"])))
        # The all-background constant field has zero gradient and no pose data.
        supported = last["value"]["common_support_posterior"] > 0.05
        stationary = gradient_norm <= self.cfg.gradient_tolerance
        return last["T"].copy(), dict(
            initial=first,
            final=last["value"],
            history=history,
            gradient_inf=gradient_norm,
            final_chart_gradient=last["gradient"],
            stationary=stationary,
            common_support_present=supported,
            converged=stationary and supported,
            scipy_message=str(fit.message),
            accepted_steps=len(history),
            evaluations=int(fit.nfev),
            fixed_population_monotone=all(
                h["after"] <= h["before"] + 1e-12 for h in history
            ),
            seconds=time.time() - started,
        )

    def run(self, initial):
        T = initial.copy()
        stages = []
        for scale in self.cfg.scales:
            T, record = self.run_scale(T, scale)
            stages.append(record)
        return T, dict(
            stages=stages,
            final=stages[-1]["final"],
            stationary=stages[-1]["stationary"],
            converged=stages[-1]["converged"],
            final_gradient_inf=stages[-1]["gradient_inf"],
            fixed_population_monotone=all(
                s["fixed_population_monotone"] for s in stages
            ),
            accuracy_improvement_proven=False,
        )

    def numerical_information(self, T, scale):
        H = np.empty((6, 6))
        eps = 1e-4
        for j in range(6):
            d = np.zeros(6)
            d[j] = eps
            H[:, j] = (
                self.chart_evaluate(T, d, scale)[2]
                - self.chart_evaluate(T, -d, scale)[2]
            ) / (2 * eps)
        asymmetry = float(np.max(np.abs(H - H.T)))
        H = 0.5 * (H + H.T)
        eigen = np.linalg.eigvalsh(H)
        rank = int(np.sum(eigen > max(float(eigen[-1]) * 1e-5, 1e-7)))
        effective_rank = int(np.sum(eigen > max(float(eigen[-1]) * 1e-3, 1e-7)))
        return dict(
            chart_hessian=H,
            eigenvalues=eigen,
            rank_at_relative_1e_5=rank,
            effective_rank_at_relative_1e_3=effective_rank,
            condition=float(eigen[-1] / max(eigen[0], 1e-15)),
            numerical_asymmetry=asymmetry,
            interpretation="local likelihood curvature only; the discrete surfel lattice can give shallow artificial tangential curvature even on a plane; full numerical rank does not resolve visibility or model bias",
        )
