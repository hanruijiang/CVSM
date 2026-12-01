"""CPU audio frontend; independent of the neural-network runtime."""
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal

SAMPLE_RATE = 16000
SEGMENT = 5 * SAMPLE_RATE
MAX_SAMPLES = 30 * SAMPLE_RATE
FRAME = 400
HOP = 160
FFT = 1024
MELS = 64
N_FRAMES = 1 + (SAMPLE_RATE - FRAME) // HOP


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Decode only the first 30 seconds; samples-by-channels float32."""
    with sf.SoundFile(str(path)) as source:
        rate = source.samplerate
        audio = source.read(frames=30 * rate, dtype="float32", always_2d=True)
    return audio, rate


def _normalize(x, axis, epsilon=1e-9):
    energy = np.sum(np.square(x), axis=axis, keepdims=True, dtype=np.float32)
    return x / np.sqrt(np.maximum(energy, np.float32(epsilon)))


def prepare_windows(waveform, sample_rate: int, *, vocals: bool = False):
    """Return deterministic one-second float32 windows for a single track."""
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim not in (1, 2) or not x.size:
        raise ValueError("expected nonempty mono or samples-by-channels audio")
    x = x[:30 * sample_rate]
    if not np.isfinite(x).all():
        raise ValueError("audio contains NaN or infinity")
    if x.ndim == 2:
        x = x.mean(axis=1, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        divisor = gcd(int(sample_rate), SAMPLE_RATE)
        x = signal.resample_poly(x, SAMPLE_RATE // divisor, sample_rate // divisor)
    x = np.asarray(x[:MAX_SAMPLES], dtype=np.float32)
    x = np.pad(x, (0, (-x.size) % SEGMENT))
    segments = x.reshape(-1, SEGMENT)
    active = np.mean(np.abs(segments), axis=1) > (0.01 if vocals else 0.0)
    if not active.any():
        raise ValueError("no usable audio after silence/vocal gating")
    segments = _normalize(segments[active], axis=1)
    windows = segments.reshape(-1, SAMPLE_RATE)
    # The original downstream model normalized axis 0 (across windows).
    # Do this once per track, not separately for each inference batch.
    return np.ascontiguousarray(_normalize(windows, axis=0), dtype=np.float32)


@lru_cache(maxsize=1)
def _hann():
    n = np.arange(FRAME, dtype=np.float32)
    w = np.float32(0.5) - np.float32(0.5) * np.cos(
        np.float32(2 * np.pi / FRAME) * n
    )
    w.setflags(write=False)
    return w


@lru_cache(maxsize=1)
def _mel_matrix():
    # TensorFlow's linear_to_mel_weight_matrix uses HTK mel-space slopes,
    # no area normalization, and explicitly zeros the DC bin.
    def hz_to_mel(hz):
        return np.float32(1127.0) * np.log(
            np.float32(1.0) + hz / np.float32(700.0)
        )

    hz = np.linspace(0, SAMPLE_RATE / 2, FFT // 2 + 1, dtype=np.float32)
    bins = hz_to_mel(hz)[:, None]
    edges = np.linspace(hz_to_mel(np.float32(60)), hz_to_mel(np.float32(7800)),
                        MELS + 2, dtype=np.float32)
    lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
    weights = np.maximum(np.float32(0), np.minimum(
        (bins - lower) / (center - lower),
        (upper - bins) / (upper - center),
    )).astype(np.float32, copy=False)
    weights[0] = 0
    weights.setflags(write=False)
    return weights


def log_mel(windows):
    """Convert (batch, 16000) float waveforms into (batch, 98, 64, 1)."""
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != SAMPLE_RATE:
        raise ValueError("expected windows with shape (batch, 16000)")
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME, axis=-1)
    frames = frames[:, ::HOP, :] * _hann()
    magnitude = np.abs(fft.rfft(frames, n=FFT, axis=-1, workers=1))
    mel = magnitude @ _mel_matrix()
    np.clip(mel, np.float32(1e-5), np.float32(1e8), out=mel)
    np.log(mel, out=mel)
    return np.ascontiguousarray(mel[..., None], dtype=np.float32)
