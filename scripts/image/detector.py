"""Image-only inference for the DeepSeek mascot."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "build/image"
MODEL = ROOT / "model/image"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def pixels(path):
    with Image.open(path) as src:
        src.draft("RGB", (512, 512))
        img = ImageOps.exif_transpose(src).convert("RGBA")
        img = img.resize((224, 224), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", img.size, "white")
    canvas.paste(img, mask=img.getchannel("A"))
    return canvas


def embedding(encoder, img):
    tensor = (np.asarray(img, dtype=np.float32) / 255 - MEAN) / STD
    vec = encoder.run(["image_embeds"], {"pixel_values": tensor.transpose(2, 0, 1)[None]})[0][0]
    return vec / np.linalg.norm(vec)


def features(vectors, anchors):
    return np.column_stack((vectors, 4 * (vectors @ anchors.T)))


def strongest_view(encoder, img, model, whole=None):
    if whole is None:
        whole = embedding(encoder, img)
    vectors = [whole]
    # Overlap the four corners so an off-centre character can fill one view.
    for y in (0, 88):
        for x in (0, 88):
            tile = img.crop((x, y, x + 136, y + 136))
            tile = tile.resize((224, 224), Image.Resampling.BICUBIC)
            vectors.append(embedding(encoder, tile))
    raw = features(np.stack(vectors), model["anchors"]) @ model["weight"] + model["bias"]
    return float(np.max(raw))


def probability(score, model):
    logit = np.asarray(score) * model["slope"] + model["offset"]
    return 1 / (1 + np.exp(-np.clip(logit, -60, 60)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    encoder = session(ASSETS / "encoder.onnx")
    with np.load(MODEL / "classifier.npz") as model:
        present = float(probability(strongest_view(encoder, pixels(args.image), model), model))
    print(json.dumps({"containsCharacter": present >= 0.5, "present": present, "absent": 1 - present}))


if __name__ == "__main__":
    main()
