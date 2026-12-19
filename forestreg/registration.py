import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .geometry import transform

REG = o3d.pipelines.registration


def cloud(p, voxel=None, normals=False):
    pc = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(np.asarray(p, dtype=np.float64))
    )
    if voxel:
        pc = pc.voxel_down_sample(voxel)
    if normals:
        pc.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=max(0.5, 3 * voxel), max_nn=40)
        )
        # Fixed sign convention makes FPFH repeatable, ICP uses unsigned planes.
        n = np.asarray(pc.normals)
        n[n[:, 2] < 0] *= -1
    return pc


def fpfh_candidates(s, t):
    rows = []
    for voxel in [0.7, 1.2]:
        sp, tp = cloud(s, voxel, True), cloud(t, voxel, True)
        sf, tf = [
            REG.compute_fpfh_feature(
                p, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100)
            )
            for p in [sp, tp]
        ]
        correspondences = REG.correspondences_from_features(sf, tf, True)
        for seed in [17, 71, 131]:
            o3d.utility.random.seed(seed)
            r = REG.registration_ransac_based_on_correspondence(
                sp,
                tp,
                correspondences,
                1.6 * voxel,
                REG.TransformationEstimationPointToPoint(False),
                3,
                [
                    REG.CorrespondenceCheckerBasedOnEdgeLength(0.85),
                    REG.CorrespondenceCheckerBasedOnDistance(1.6 * voxel),
                ],
                REG.RANSACConvergenceCriteria(300000, 0.999),
            )
            rows.append(
                dict(
                    T=np.array(r.transformation),
                    method="fpfh_%.1f_%d" % (voxel, seed),
                    retrieval=r.fitness,
                )
            )
            print(
                "FPFH",
                voxel,
                seed,
                round(r.fitness, 4),
                round(r.inlier_rmse, 4),
                flush=True,
            )
    return rows


def icp(sp, tp, T, radius, iterations=40, plane=True, reverse=False):
    estimator = (
        REG.TransformationEstimationPointToPlane(REG.HuberLoss(max(radius * 0.3, 0.03)))
        if plane
        else REG.TransformationEstimationPointToPoint(False)
    )
    if reverse:
        result = REG.registration_icp(
            tp,
            sp,
            radius,
            np.linalg.inv(T),
            estimator,
            REG.ICPConvergenceCriteria(1e-7, 1e-7, iterations),
        )
        return np.linalg.inv(result.transformation)
    return np.array(
        REG.registration_icp(
            sp,
            tp,
            radius,
            T,
            estimator,
            REG.ICPConvergenceCriteria(1e-7, 1e-7, iterations),
        ).transformation
    )


class Validator:
    def __init__(self, s, t, sv, tv):
        self.s, self.t = np.asarray(s), np.asarray(t)
        self.st, self.tt = cKDTree(s), cKDTree(t)
        self.sv, self.tv = np.asarray(sv), np.asarray(tv)
        # Fixed population: keep evenly spaced points, not residual-dependent.
        self.sv = self.sv[:: max(1, len(self.sv) // 18000)]
        self.tv = self.tv[:: max(1, len(self.tv) // 18000)]
        self.sq = np.percentile(self.sv[:, 2], [33, 66])
        self.tq = np.percentile(self.tv[:, 2], [33, 66])

    def score(self, T, radius=0.6, details=False):
        ds, _ = self.tt.query(transform(self.sv, T), workers=1)
        dt, _ = self.st.query(transform(self.tv, np.linalg.inv(T)), workers=1)
        # Equal weight per native height band reduces dominant ground influence.
        bands = []
        for d, p, q in [(ds, self.sv, self.sq), (dt, self.tv, self.tq)]:
            layer = np.searchsorted(q, p[:, 2])
            bands.append(
                [
                    float(np.mean(np.exp(-0.5 * (d[layer == i] / radius) ** 2)))
                    for i in range(3)
                    if np.any(layer == i)
                ]
            )
        value = 0.45 * np.mean(bands[0]) + 0.55 * np.mean(bands[1])
        if not details:
            return float(value)
        return dict(
            score=float(value),
            height_band_scores=bands,
            tls_to_uls_inlier_0_3=float(np.mean(ds < 0.3)),
            uls_to_tls_inlier_0_3=float(np.mean(dt < 0.3)),
            tls_to_uls_median=float(np.median(ds)),
            uls_to_tls_median=float(np.median(dt)),
            tls_to_uls_inlier_rmse=float(np.sqrt(np.mean(ds[ds < 0.3] ** 2)))
            if (ds < 0.3).any()
            else None,
            uls_to_tls_inlier_rmse=float(np.sqrt(np.mean(dt[dt < 0.3] ** 2)))
            if (dt < 0.3).any()
            else None,
        )


def bev_candidates(source, target, step=10):
    """Correlate vertical extent and log density under discrete yaw rotations."""
    from scipy.signal import fftconvolve
    from scipy.spatial.transform import Rotation

    scale = max(0.8, max(np.ptp(p, axis=0)[:2].max() for p in (source, target)) / 400)

    def raster(p):
        xy = np.floor(p[:, :2] / scale).astype(int)
        origin = xy.min(0)
        ij = tuple((xy - origin).T)
        shape = tuple((xy - origin).max(0) + 1)
        count = np.zeros(shape)
        hi = np.full(shape, -np.inf)
        lo = np.full(shape, np.inf)
        np.add.at(count, ij, 1)
        np.maximum.at(hi, ij, p[:, 2])
        np.minimum.at(lo, ij, p[:, 2])
        layers = [np.maximum(hi - lo, 0), np.log1p(count)]
        return origin, [a / max(np.linalg.norm(a), 1e-9) for a in layers]

    a, maps = raster(target)
    rows = []
    for angle in range(0, 360, step):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
        b, rot = raster(transform(source, T))
        scores = sum(fftconvolve(x, y[::-1, ::-1]) for x, y in zip(maps, rot))
        peak = np.unravel_index(scores.argmax(), scores.shape)
        T[:2, 3] = (a - b + peak - np.array(rot[0].shape) + 1) * scale
        T[2, 3] = np.percentile(target[:, 2], 5) - np.percentile(source[:, 2], 5)
        rows.append((scores[peak], T))
    return [T for _, T in sorted(rows, key=lambda row: -row[0])[:5]]
