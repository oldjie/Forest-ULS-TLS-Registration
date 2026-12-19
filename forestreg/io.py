"""Load metric XYZ data while preserving real returns."""

from pathlib import Path

import laspy
import numpy as np

from .surfel import observed_grid


def read_points(path, voxel=0.08):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        p = np.load(path, allow_pickle=False)
    elif path.suffix.lower() in (".las", ".laz"):
        parts = []
        with laspy.open(path) as stream:
            for batch in stream.chunk_iterator(1_000_000):
                parts.append(
                    observed_grid(np.column_stack((batch.x, batch.y, batch.z)), voxel)[
                        0
                    ]
                )
        p = np.concatenate(parts) if parts else np.empty((0, 3))
    else:
        raise ValueError("Expected LAS, LAZ or NPY")
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or len(p) < 30:
        raise ValueError("Expected at least 30 finite XYZ points")
    return observed_grid(p, voxel)[0]
