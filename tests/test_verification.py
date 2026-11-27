import hashlib
import json
import unittest
import numpy as np
from magnetopt.evaluate import ROOT, calculate_bx, evaluate, field_metrics, spherical_points


class VerificationTests(unittest.TestCase):
    def test_axial_dipole_field(self):
        bx = calculate_bx(np.array([[1., 0., 0.]]), np.array([0.]),
                          np.array([1.]), np.array([[0., 0., 0.]]))
        self.assertAlmostEqual(float(bx[0]), 1.47 / (2 * np.pi), places=12)
        self.assertEqual(field_metrics(bx)['ppm'], 0.)

    def test_reference_geometry(self):
        self.assertEqual(len(spherical_points()), 65267)
        actual = evaluate(ROOT / 'data/coordinates.npz', ROOT / 'results/reference/best_result.npz')
        expected = json.loads((ROOT / 'results/reference/metrics.json').read_text())
        self.assertAlmostEqual(actual['optimized']['ppm'], expected['optimized']['ppm'], delta=0.5)
        self.assertAlmostEqual(actual['optimized']['mean_bx_T'], expected['optimized']['mean_bx_T'], delta=1e-7)

    def test_data_integrity(self):
        manifest = json.loads((ROOT / 'data/provenance.json').read_text())
        for file in (ROOT / 'data/coordinates.npz', ROOT / 'results/reference/best_result.npz'):
            with np.load(file, allow_pickle=False) as data:
                for key in data.files:
                    self.assertEqual(hashlib.sha256(data[key].tobytes()).hexdigest(), manifest[key]['array_sha256'])


if __name__ == '__main__':
    unittest.main()
