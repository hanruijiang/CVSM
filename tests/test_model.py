import unittest

import numpy as np

from cvsm import CVSM


class ModelTests(unittest.TestCase):
    def test_checkpoint_and_batch_invariance(self):
        x = np.random.default_rng(1).normal(0, 0.1, 80000).astype(np.float32)
        model = CVSM(batch_size=2)
        first = model.embed_waveform(x, 16000)
        model.batch_size = 5
        second = model.embed_waveform(x, 16000)
        self.assertEqual(first.shape, (1280,))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.isfinite(first).all())
        self.assertAlmostEqual(float(np.linalg.norm(first)), 1.0, places=5)
        np.testing.assert_allclose(first, second, rtol=1e-4, atol=1e-5)

    def test_projection(self):
        x = np.random.default_rng(2).normal(0, 0.1, 16000).astype(np.float32)
        vector = CVSM(projection=True).embed_waveform(x, 16000)
        self.assertEqual(vector.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
