import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from forestreg.geometry import transform, weighted_rigid
from forestreg.occupancy import FieldConfig, patch_hypotheses
from forestreg.pipeline import register


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(22)
        centers = rng.uniform(-5, 5, (18, 3))
        self.p = centers.repeat(100, 0) + rng.normal(size=(1800, 3)) * [0.03, 0.03, 0.7]
        self.T = np.eye(4)
        self.T[:3, :3] = Rotation.from_euler("z", 30, degrees=True).as_matrix()
        self.T[:3, 3] = [14, -3, 2]
        self.q = transform(self.p, self.T)

    def test_rigid(self):
        np.testing.assert_allclose(
            weighted_rigid(self.p, self.q, np.ones(len(self.p))), self.T, atol=1e-9
        )

    def test_global(self):
        np.testing.assert_allclose(register(self.p, self.q), self.T, atol=0.03)

    def test_world_frames(self):
        p = self.p + [500000, 4000000, 0]
        q = transform(p, self.T)
        fit = register(p, q, initial=self.T, refine=True)
        np.testing.assert_allclose(transform(p, fit), q, atol=0.01)

    def test_reflection(self):
        with self.assertRaises(ValueError):
            register(self.p, self.q, initial=np.diag([-1, 1, 1, 1]))

    def test_occupancy_direction(self):
        p = np.random.default_rng(4).uniform(-1, 1, (400, 3))
        peaks = patch_hypotheses(
            p, p + [0.2, 0, 0], np.zeros(3), FieldConfig(query_half=1.5, search=0.5)
        )
        np.testing.assert_allclose(peaks[0]["displacement"], [0.2, 0, 0], atol=0.02)
