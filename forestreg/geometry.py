import numpy as np
from scipy.spatial.transform import Rotation


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def se3_exp(delta):
    w, v = np.asarray(delta[:3]), np.asarray(delta[3:])
    theta = np.linalg.norm(w)
    W = skew(w)
    if theta < 1e-7:
        V = (
            np.eye(3)
            + (0.5 - theta * theta / 24) * W
            + (1 / 6 - theta * theta / 120) * (W @ W)
        )
    else:
        V = (
            np.eye(3)
            + (1 - np.cos(theta)) / theta**2 * W
            + (theta - np.sin(theta)) / theta**3 * (W @ W)
        )
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(w).as_matrix()
    T[:3, 3] = V @ v
    return T


def transform(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


def fixed_system(source_points, target_points, normals, T, reverse=False):
    """Normals are native source normals for reverse, fixed target otherwise."""
    p = transform(source_points, T)
    n = normals @ T[:3, :3].T if reverse else normals
    r = np.einsum("ij,ij->i", p - target_points, n)
    anchor = target_points if reverse else p
    return r, np.column_stack((np.cross(anchor, n), n))


def weighted_rigid(s, t, w):
    w = w / max(w.sum(), 1e-20)
    cs = np.sum(s * w[:, None], axis=0)
    ct = np.sum(t * w[:, None], axis=0)
    u, _, vt = np.linalg.svd((s - cs).T @ (w[:, None] * (t - ct)))
    R = vt.T @ np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)]) @ u.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = ct - R @ cs
    return T
