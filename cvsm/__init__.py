"""Inference for the HT-Demucs m4all_cvsm_art checkpoint."""
__all__ = ["CVSM"]


def __getattr__(name):
    if name == "CVSM":
        from .model import CVSM
        return CVSM
    raise AttributeError(name)
