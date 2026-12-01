"""Command-line extraction of track embeddings."""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Extract m4all_cvsm_art embeddings")
    parser.add_argument("audio", type=Path, nargs="+", help="audio file(s)")
    parser.add_argument("--output", type=Path, required=True, help="output .npy file")
    parser.add_argument("--vocals", action="store_true", help="input is an isolated vocal stem")
    parser.add_argument("--projection", action="store_true", help="use the 512-D projection head")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.output.suffix.lower() != ".npy":
        parser.error("--output must end in .npy")
    if any(args.output.resolve() == path.resolve() for path in args.audio):
        parser.error("output cannot overwrite an input file")

    from .model import CVSM

    model = CVSM(projection=args.projection, batch_size=args.batch_size)
    vectors = []
    for path in args.audio:
        try:
            vectors.append(model.embed_file(path, vocals=args.vocals))
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"{path}: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.save(output, np.stack(vectors), allow_pickle=False)


if __name__ == "__main__":
    main()
