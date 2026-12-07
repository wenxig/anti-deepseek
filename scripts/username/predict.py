import argparse
import json
import unicodedata
from pathlib import Path

import joblib

MODEL = Path(__file__).resolve().parents[2] / "model/username"


def normalize(name):
    name = unicodedata.normalize("NFKC", name).strip().casefold()
    if not name:
        raise ValueError("用户名不能为空")
    return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="根据用户名预测命名风格")
    parser.add_argument("username")
    args = parser.parse_args()
    classifier = joblib.load(MODEL / "classifier.joblib")
    try:
        label = classifier.predict([normalize(args.username)])[0]
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"username": args.username, "label": label}, ensure_ascii=False))
