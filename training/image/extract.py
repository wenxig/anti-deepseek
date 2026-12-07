"""Cache image embeddings and perceptual hashes for training."""
import argparse
import hashlib
import json
import random
import sys
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

from training_features import ASSETS, DATASET, embedding, pixels, session


def phash(img):
    gray = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
    low = dctn(gray, type=2)[:8, :8]
    return np.packbits(low > np.median(low)).tobytes().hex()


def extract(positive, negative, negative_limit):
    encoder = session(ASSETS / "encoder.onnx")
    with sqlite3.connect(ASSETS / "clip-v1.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS images (digest TEXT PRIMARY KEY, vec BLOB, phash TEXT)")
        records = []
        skipped = []
        for label, directory in [(1, positive), (0, negative)]:
            paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".webp", ".png"})
            if label == 0:
                paths = sorted(random.Random(4207).sample(paths, min(negative_limit, len(paths))))
            if not paths:
                raise ValueError(f"No images in {directory}")
            for i, path in enumerate(paths, 1):
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                row = db.execute("SELECT vec, phash FROM images WHERE digest=?", (digest,)).fetchone()
                if row is None:
                    try:
                        img = pixels(path)
                    except (OSError, Image.DecompressionBombError) as exc:
                        skipped.append(dict(file=str(path), reason=str(exc)))
                        print(f"Skipping {path}: {exc}", file=sys.stderr)
                        continue
                    row = embedding(encoder, img).tobytes(), phash(img)
                    db.execute("INSERT INTO images VALUES (?, ?, ?)", (digest, *row))
                records.append((path, label, digest, np.frombuffer(row[0], np.float32), int(row[1], 16)))
                if i % 50 == 0:
                    db.commit()
                    print(f"{directory.name}: {i}/{len(paths)}", flush=True)
            db.commit()
    (ASSETS / "skipped.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=2) + "\n")
    return records


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive", type=Path, default=DATASET / "deepseek-images")
    parser.add_argument("--negative", type=Path, default=Path.home() / "Pictures/TestExmaple_副本")
    parser.add_argument("--negative-limit", type=int, default=160)
    args = parser.parse_args()
    if args.negative_limit < 1:
        parser.error("--negative-limit must be positive")
    return args


if __name__ == "__main__":
    args = arguments()
    extract(args.positive, args.negative, args.negative_limit)
