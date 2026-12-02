"""Train a two-source linear classifier over frozen MobileNetV2 features."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

from .evaluate_leaf_external import FOLDERS
from .leaf_disease import ARCHIVE, LABELS, REPORT, ROOT, backbone, features, pixels

MODEL = ROOT / "models/leaf_multisource.npz"
RESULT = ROOT / "evaluation/leaf_multisource.json"


def train():
    pv = ROOT / "disease_data/plantvillage"
    groups = json.loads((pv / "leaf-map.json").read_text())
    records = []
    with ZipFile(ARCHIVE) as archive:
        split = json.loads(REPORT.read_text())
        for partition in ("training_files", "test_files"):
            for name in split[partition]:
                records.append(("FieldVitis", name, name.split("/")[0], partition == "test_files"))
        for folder, label in FOLDERS.items():
            paths = sorted((pv / "raw/color" / folder).glob("*"))
            paths = [p for p in paths if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            ids = []
            for p in paths:
                key = p.stem.split("___")[-1].strip().lower()
                choices = [g for g in groups.get(key, []) if g.startswith(folder + ":::")]
                ids.append(choices[0] if len(choices) == 1 else p.name)
            _, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                           .split(paths, groups=ids))
            test = set(test)
            for i, p in enumerate(paths):
                records.append(("PlantVillage", p.relative_to(pv).as_posix(), label, i in test))
        batches = []
        network = backbone()
        for start in range(0, len(records), 32):
            batch = [pixels(io.BytesIO(archive.read(name)) if source == "FieldVitis" else pv / name)
                     for source, name, _, _ in records[start:start + 32]]
            batches.append(features(network, batch))
    x = np.concatenate(batches)
    sources, names, labels, test = map(np.array, zip(*records))
    # Equal weight for each source/class pair during fitting.
    weights = np.ones(len(labels))
    for source in np.unique(sources):
        for label in LABELS:
            mask = (sources == source) & (labels == label) & ~test
            weights[mask] = (~test).sum() / (8 * mask.sum())
    head = LogisticRegression(max_iter=1500).fit(x[~test], labels[~test], sample_weight=weights[~test])
    results = {}
    for source in np.unique(sources):
        mask = test & (sources == source)
        pred = head.predict(x[mask])
        results[source] = dict(metrics=classification_report(labels[mask], pred, labels=LABELS,
                               output_dict=True, zero_division=0), labels=LABELS,
                               matrix=confusion_matrix(labels[mask], pred, labels=LABELS).tolist(),
                               files=names[mask].tolist())
    np.savez(MODEL, labels=head.classes_, weights=head.coef_, bias=head.intercept_)
    RESULT.write_text(json.dumps(results, indent=2))
    print({s: r["metrics"]["accuracy"] for s, r in results.items()})


if __name__ == "__main__":
    train()
