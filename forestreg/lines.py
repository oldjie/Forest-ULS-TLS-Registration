import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .geometry import fixed_system, se3_exp, transform


def plane_basis(axis):
    # Choose the coordinate axis least aligned with each branch.
    reference = np.eye(3)[np.argmin(np.abs(axis), axis=1)]
    n = np.cross(axis, reference)
    n /= np.linalg.norm(n, axis=1)[:, None]
    return n, np.cross(axis, n)


def persistent_lines(points):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    features = []
    for radius, nn in [(0.45, 40), (0.9, 100)]:
        pc.estimate_covariances(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=nn)
        )
        e, v = np.linalg.eigh(np.asarray(pc.covariances))
        linearity = (e[:, 2] - e[:, 1]) / np.maximum(e[:, 2], 1e-12)
        features.append((linearity, v[:, :, 2], e[:, 2]))
    a, b = features
    stable = (a[0] > 0.65) & (b[0] > 0.65) & (a[2] > 0.008) & (b[2] > 0.03)
    stable &= np.abs(np.sum(a[1] * b[1], axis=1)) > 0.97
    ids = np.flatnonzero(stable)
    # One representative per 30cm cell; dense trunks cannot overwhelm branches.
    order = np.argsort(-(a[0][ids] * b[0][ids]))
    _, first = np.unique(
        np.floor(points[ids[order]] / 0.3).astype(int), axis=0, return_index=True
    )
    ids = ids[order[first]]
    return points[ids], b[1][ids], np.sqrt(a[0][ids] * b[0][ids])


def fixed(groups, T):
    aa = []
    rr = []
    ww = []
    for s, t, n1, n2, w, reverse in groups:
        r1, A1 = fixed_system(s, t, n1, T, reverse)
        r2, A2 = fixed_system(s, t, n2, T, reverse)
        aa.append(np.stack((A1, A2), axis=1))
        rr.append(np.column_stack((r1, r2)))
        ww.append(w)
    return np.concatenate(aa), np.concatenate(rr), np.concatenate(ww)


def energy(groups, T, c):
    _, r, w = fixed(groups, T)
    return float(np.sum(w * c * c * np.log1p(np.sum(r * r, axis=1) / c**2)))


class LineRefiner:
    def __init__(self, source, target):
        self.s, self.sv, self.sq = source
        self.t, self.tv, self.tq = target
        self.st = cKDTree(self.s)
        self.tt = cKDTree(self.t)
        self.sn = plane_basis(self.sv)
        self.tn = plane_basis(self.tv)
        self.sb = np.floor(self.s / 3).astype(int)
        self.tb = np.floor(self.t / 3).astype(int)

    def groups(self, T, gate):
        ds, j = self.tt.query(
            transform(self.s, T), distance_upper_bound=gate, workers=2
        )
        dt, i = self.st.query(
            transform(self.t, np.linalg.inv(T)), distance_upper_bound=gate, workers=2
        )
        j = np.minimum(j, len(self.t) - 1)
        i = np.minimum(i, len(self.s) - 1)
        sm = (ds < gate) & (
            np.abs(np.sum((self.sv @ T[:3, :3].T) * self.tv[j], axis=1)) > 0.94
        )
        tm = (dt < gate) & (
            np.abs(np.sum((self.sv[i] @ T[:3, :3].T) * self.tv, axis=1)) > 0.94
        )
        result = []
        for s, t, n1, n2, cells, q, reverse in [
            (
                self.s[sm],
                self.t[j[sm]],
                self.tn[0][j[sm]],
                self.tn[1][j[sm]],
                self.sb[sm],
                np.sqrt(self.sq[sm] * self.tq[j[sm]]),
                False,
            ),
            (
                self.s[i[tm]],
                self.t[tm],
                self.sn[0][i[tm]],
                self.sn[1][i[tm]],
                self.tb[tm],
                np.sqrt(self.sq[i[tm]] * self.tq[tm]),
                True,
            ),
        ]:
            _, inverse, counts = np.unique(
                cells, axis=0, return_inverse=True, return_counts=True
            )
            w = q / counts[inverse]
            result.append((s, t, n1, n2, w, reverse))
        return result

    def run(self, initial):
        T = initial.copy()
        history = []
        stages = []
        valid = True
        for gate, c in [(1.2, 0.2), (0.65, 0.12), (0.35, 0.07), (0.2, 0.045)]:
            reason = "iteration_limit"
            for it in range(100):
                groups = self.groups(T, gate)
                if sum(len(g[0]) for g in groups) < 60:
                    valid = False
                    reason = "insufficient_linear_support"
                    break
                A, r, w = fixed(groups, T)
                w = w / (1 + np.sum(r * r, axis=1) / c**2)
                B = A.reshape(-1, 6)
                v = r.ravel()
                weights = np.repeat(w, 2)
                H = B.T @ (weights[:, None] * B)
                g = B.T @ (weights * v)
                before = energy(groups, T, c)
                after = before
                accepted = False
                damping = 1e-5
                for _ in range(12):
                    try:
                        delta = np.linalg.solve(
                            H + damping * np.diag(np.maximum(np.diag(H), 1e-8)), -g
                        )
                    except np.linalg.LinAlgError:
                        damping *= 10
                        continue
                    proposal = se3_exp(delta) @ T
                    after = energy(groups, proposal, c)
                    if after < before:
                        T = proposal
                        accepted = True
                        break
                    damping *= 10
                history.append(
                    dict(
                        gate=gate,
                        iteration=it,
                        pairs=len(r),
                        accepted=accepted,
                        before=before,
                        after=after,
                    )
                )
                if not accepted:
                    reason = "no_descent"
                    break
                if (
                    np.linalg.norm(delta[3:]) < 2e-5
                    and np.linalg.norm(delta[:3]) < 1e-6
                ):
                    reason = "small_step"
                    break
            stages.append(dict(gate=gate, reason=reason, iterations=it + 1))
            if not valid:
                break
        return T, dict(valid=valid, history=history, stages=stages)
