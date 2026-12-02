"""Evaluate the frozen FieldVitis classifier on PlantVillage raw color images."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from .leaf_disease import ARCHIVE, HEAD, ROOT, LABELS, backbone, features, pixels

FOLDERS = {
    "Grape___Black_rot": "Black_rot",
    "Grape___Esca_(Black_Measles)": "Esca",
    "Grape___healthy": "Healthy",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Leaf_blight",
}


def evaluate():
    source = ROOT / "disease_data/plantvillage/raw/color"
    seen = set()
    with ZipFile(ARCHIVE) as archive:
        for name in archive.namelist():
            if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}:
                seen.add(hashlib.sha256(pixels(io.BytesIO(archive.read(name)))).digest())
    network = backbone()
    rows = []
    skipped = []
    with np.load(HEAD, allow_pickle=False) as head:
        for folder, label in FOLDERS.items():
            paths = sorted(p for p in (source / folder).iterdir()
                           if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if not paths:
                raise ValueError(f"No images in {folder}")
            for start in range(0, len(paths), 32):
                batch, names = [], []
                for path in paths[start:start + 32]:
                    array = pixels(path)
                    digest = hashlib.sha256(array).digest()
                    if digest in seen:
                        skipped.append(str(path.relative_to(source)))
                        continue
                    seen.add(digest)
                    names.append(path.relative_to(source).as_posix())
                    batch.append(array)
                if batch:
                    scores = features(network, batch) @ head["weights"].T + head["bias"]
                    predictions = head["labels"][scores.argmax(axis=1)]
                    rows.extend(dict(file=name, expected=label, predicted=str(pred))
                                for name, pred in zip(names, predictions))
    expected = [r["expected"] for r in rows]
    predicted = [r["predicted"] for r in rows]
    report = classification_report(expected, predicted, labels=LABELS,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(expected, predicted, labels=LABELS).tolist()
    print(len(rows), len(skipped), matrix, report["macro avg"], flush=True)
    report.update(labels=LABELS, confusion_matrix=matrix, skipped_duplicates=skipped,
                  head_sha256=hashlib.sha256(HEAD.read_bytes()).hexdigest(), images=rows)
    output = ROOT / "evaluation/leaf_disease_plantvillage.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    evaluate()
