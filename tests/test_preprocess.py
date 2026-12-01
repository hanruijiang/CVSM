import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from cvsm.preprocess import log_mel, prepare_windows, read_audio


class PreprocessingTests(unittest.TestCase):
    def test_silence_and_vocal_gate(self):
        with self.assertRaises(ValueError):
            prepare_windows(np.zeros(16000, np.float32), 16000)
        with self.assertRaises(ValueError):
            prepare_windows(np.full(80000, 0.001, np.float32), 16000, vocals=True)

    def test_resample_padding_and_channels(self):
        x = np.ones((48000, 2), dtype=np.float32) * 0.1
        windows = prepare_windows(x, 48000)
        self.assertEqual(windows.shape, (5, 16000))
        self.assertEqual(windows.dtype, np.float32)
        np.testing.assert_allclose(windows[1:], 0, atol=1e-6)
        np.testing.assert_allclose(
            np.linalg.norm(windows), 1.0, atol=1e-6
        )

    def test_file_decode(self):
        with TemporaryDirectory() as directory:
            p = Path(directory) / "test.wav"
            sf.write(p, np.zeros((16000, 2), np.float32), 16000)
            x, rate = read_audio(p)
            self.assertEqual(x.shape, (16000, 2))
            self.assertEqual(rate, 16000)
            self.assertEqual(x.dtype, np.float32)

    def test_feature_shape_and_silence(self):
        result = log_mel(np.zeros((2, 16000), np.float32))
        self.assertEqual(result.shape, (2, 98, 64, 1))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, np.log(1e-5), atol=1e-6)

    def test_feature_reference(self):
        import tensorflow as tf

        rng = np.random.default_rng(21)
        t = np.arange(16000, dtype=np.float32) / 16000
        x = np.stack([rng.normal(0, 0.1, 16000),
                      np.sin(2 * np.pi * 440 * t),
                      np.zeros(16000)]).astype(np.float32)
        stft = tf.signal.stft(x, 400, 160, 1024)
        weights = tf.signal.linear_to_mel_weight_matrix(64, 513, 16000, 60, 7800)
        expected = tf.math.log(tf.clip_by_value(tf.abs(stft) @ weights, 1e-5, 1e8))
        # Near the log floor, cancellation in different FFT libraries can
        # amplify tiny absolute differences, especially for pure tones.
        np.testing.assert_allclose(log_mel(x)[..., 0], expected.numpy(),
                                   rtol=3e-3, atol=3e-2)


if __name__ == "__main__":
    unittest.main()
