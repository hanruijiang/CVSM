# CVSM — m4all_cvsm_art inference

Inference-only repository for [Contrastive Vocal Similarity Modeling](https://arxiv.org/abs/2510.03025).

The sole retained checkpoint is the paper's HT-Demucs-trained `m4all_cvsm_art` (the original repository spells its directory `m4all_cvsmart`). It is preserved byte-for-byte. No training, dataset metadata, downstream classifiers or source separation are needed for inference on a mixture or an already separated vocal stem.

## Install

Use Python 3.10 or 3.11 in a virtual environment:

```sh
python -m pip install -r requirements.txt
```

The preprocessing backend is NumPy + SciPy (native vectorized operations, single-precision FFT, polyphase resampling) and SoundFile for decoding. It does not import TensorFlow, librosa, PyTorch, Demucs or Open-Unmix. TensorFlow/Keras 2 is used only to restore the original checkpoint and run EfficientNet. CPU is sufficient; accelerator support depends on the TensorFlow installation. The preprocessing implementation is OS-independent; full inference requires a compatible TensorFlow wheel. Windows native GPU is not required.

## Inference

```sh
python -m cvsm song.wav --output embedding.npy
python -m cvsm first.flac second.wav --output embeddings.npy
python -m cvsm vocal.wav --vocals --output vocal.npy
python -m cvsm song.wav --projection --output projected.npy
```

Files supported by the installed libsndfile are accepted (WAV/FLAC/OGG and MP3 where supported). Output is a float32 NumPy array of shape (number of input files, 1280), or (number of input files, 512) with the optional original contrastive projection head. The model is loaded once. The default 1280-dimensional embedding is the representation used by the original artist similarity evaluation.

```python
from cvsm import CVSM

model = CVSM()
a = model.embed_file("first.wav")
b = model.embed_file("second.wav")
similarity = float(a @ b)  # cosine similarity of unit-normalized vectors
```

`embed_waveform(waveform, sample_rate)` also accepts a float waveform, mono or samples-by-channels. The first 30 seconds are used, as in the original data pipeline. Audio is mixed to mono and resampled to 16 kHz. Five-second excerpts are zero-padded at the end, silent excerpts are discarded, and each retained excerpt is L2-normalized before splitting into one-second windows. `--vocals` additionally discards five-second excerpts with mean absolute amplitude <= 0.01, matching the original vocal gate; it assumes a pre-separated stem, not a mixture.

Each retained five-second excerpt is L2-normalized before being split into one-second windows. No additional normalization is applied across windows. This matches the effective waveform normalization used by the original downstream inference scripts and makes embeddings independent of the requested batch size, up to floating-point differences. Unlike the original mixture evaluation, no separate stem is required to select mixture excerpts, so those results need not be identical. All-silent/filtered audio raises an error rather than returning a misleading embedding.

Log-mel features use the original 400-sample periodic Hann window, 160-sample hop, 1024 FFT, magnitude (not power), 64 HTK mel bands between 60 and 7800 Hz, no centering or end padding, and natural log after clipping. The encoder receives 98 x 64 x 1 features. Window embeddings are mean-pooled and L2-normalized.

The polyphase resampler differs from the historical librosa resampler; non-16-kHz waveforms are not expected to be bit-identical.

## Verification

```sh
python -m unittest discover -s tests -v
```

Tests cover feature parity with TensorFlow, input preparation, checkpoint restoration and batch-size invariance. Checkpoint loading rejects unmatched model variables; training-only optimizer and contrastive loss weights are intentionally ignored.

The original network was adapted from Google Research COLA; the original CVSM paper and pretrained checkpoint remain the basis of this implementation.
