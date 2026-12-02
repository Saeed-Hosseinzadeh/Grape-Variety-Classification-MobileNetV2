"""Fit and use a four-class grape leaf baseline with frozen ImageNet features."""
import argparse
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "disease_data" / "fieldvitis.zip"
HEAD = ROOT / "models" / "leaf_disease_head.npz"
REPORT = ROOT / "evaluation" / "leaf_disease_baseline.json"
LABELS = ("Black_rot", "Esca", "Healthy", "Leaf_blight")


def pixels(source):
    with Image.open(source) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        resized = ImageOps.pad(rgb, (224, 224), method=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)


@lru_cache(maxsize=1)
def backbone():
    return MobileNetV2(weights="imagenet", include_top=False, pooling="avg",
                       input_shape=(224, 224, 3))


def features(network, batch):
    values = preprocess_input(np.asarray(batch, dtype=np.float32))
    return network(values, training=False).numpy()


def train():
    images, targets, names = [], [], []
    seen = {}
    folders = {label.lower().replace("_", ""): label for label in LABELS}
    with ZipFile(ARCHIVE) as archive:
        for name in sorted(archive.namelist()):
            path = Path(name)
            if "__MACOSX" in path.parts or path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif"
            }:
                continue
            folder = "".join(c for c in path.parent.name.lower() if c.isalpha())
            label = folders.get(folder)
            if label is None:
                raise ValueError(f"Unknown class folder in {name}")
            array = pixels(io.BytesIO(archive.read(name)))
            digest = hashlib.sha256(array.tobytes()).digest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Conflicting labels for {name}")
                continue
            seen[digest] = label
            images.append(array)
            targets.append(label)
            names.append(name)
    if set(targets) != set(LABELS):
        raise ValueError("Expected all four FieldVitis classes")
    fit, test = train_test_split(np.arange(len(images)), stratify=targets,
                                 test_size=0.2, random_state=42)
    network = backbone()
    x = np.concatenate([features(network, images[i:i + 16])
                        for i in range(0, len(images), 16)])
    y = np.array(targets)
    head = LogisticRegression(class_weight="balanced", max_iter=1500, random_state=42)
    head.fit(x[fit], y[fit])
    predictions = head.predict(x[test])
    report = classification_report(y[test], predictions, labels=list(LABELS),
                                   output_dict=True, zero_division=0)
    report.update(labels=LABELS, confusion_matrix=confusion_matrix(
        y[test], predictions, labels=list(LABELS)).tolist(),
        training_files=[names[i] for i in fit], test_files=[names[i] for i in test])
    HEAD.parent.mkdir(exist_ok=True)
    REPORT.parent.mkdir(exist_ok=True)
    np.savez(HEAD, weights=head.coef_, bias=head.intercept_, labels=head.classes_)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Train {len(fit)}, test {len(test)}, accuracy {report['accuracy']:.3f}")


def predict(path, model_path=None):
    with np.load(model_path or ROOT / "models/leaf_multisource.npz", allow_pickle=False) as head:
        x = features(backbone(), [pixels(path)])
        scores = (x @ head["weights"].T + head["bias"])[0]
        probs = np.exp(scores - scores.max())
        index = int(probs.argmax())
        return str(head["labels"][index]), float(probs[index] / probs.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("train")
    commands.add_parser("predict").add_argument("image", type=Path)
    args = parser.parse_args()
    if args.action == "train":
        train()
    else:
        print(*predict(args.image))

