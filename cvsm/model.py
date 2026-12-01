"""Restore and run only the pretrained CVSM inference network.

Architecture follows the original CVSM network, adapted from COLA.
"""
from pathlib import Path

import numpy as np
import tensorflow as tf

from .preprocess import MELS, N_FRAMES, log_mel, prepare_windows, read_audio

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1] / "models" / "htdemucs" / "m4all_cvsmart"
)


def _build_models():
    inputs = tf.keras.Input(shape=(N_FRAMES, MELS, 1), dtype=tf.float32)
    efficient_net = tf.keras.applications.EfficientNetB0(
        include_top=False, weights=None, input_shape=(N_FRAMES, MELS, 1),
        pooling="max",
    )
    encoder = tf.keras.Model(
        efficient_net.inputs, efficient_net.outputs, name="encoder"
    )
    features = encoder(inputs)
    projected = tf.keras.layers.Dense(512, activation="linear")(features)
    projected = tf.keras.layers.LayerNormalization()(projected)
    projected = tf.keras.layers.Activation("tanh")(projected)
    # Weighted layer order matches the historical waveform-input model:
    # encoder, dense, layer normalization. The removed TF signal ops had no weights.
    embedding_model = tf.keras.Model(inputs, projected)
    feature_model = tf.keras.Model(inputs, features)
    return embedding_model, feature_model


class CVSM:
    """Reusable inference session; returns one unit-normalized vector per track."""

    def __init__(self, *, checkpoint=DEFAULT_CHECKPOINT, projection=False,
                 batch_size=16):
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        checkpoint = Path(checkpoint)
        prefix = tf.train.latest_checkpoint(str(checkpoint)) if checkpoint.is_dir() else str(checkpoint)
        if not prefix or not Path(prefix + ".index").is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        embedding_model, feature_model = _build_models()
        # Original checkpoint root has an embedding_model dependency. Restore
        # this subtree without the contrastive training wrapper or optimizer.
        status = tf.train.Checkpoint(embedding_model=embedding_model).restore(prefix)
        status.assert_existing_objects_matched()
        status.expect_partial()
        self.model = embedding_model if projection else feature_model
        self.model.trainable = False
        self.dimension = 512 if projection else 1280

    def embed_waveform(self, waveform, sample_rate, *, vocals=False):
        windows = prepare_windows(waveform, sample_rate, vocals=vocals)
        outputs = []
        for start in range(0, len(windows), self.batch_size):
            features = log_mel(windows[start:start + self.batch_size])
            outputs.append(self.model(features, training=False).numpy())
        vector = np.concatenate(outputs, axis=0).mean(axis=0, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("model returned a non-finite or zero embedding")
        return np.asarray(vector / norm, dtype=np.float32)

    def embed_file(self, path, *, vocals=False):
        waveform, sample_rate = read_audio(path)
        return self.embed_waveform(waveform, sample_rate, vocals=vocals)
