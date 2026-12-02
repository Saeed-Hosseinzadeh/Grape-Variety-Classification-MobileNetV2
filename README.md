# Grape Leaf Disease Classifier

A Persian-language Streamlit application for screening grape leaves for
black rot, Esca and leaf blight. The fourth class represents healthy leaves.
Upload a leaf photo to see the predicted class and model score.

## Quick start

Use Python 3.11. From the repository directory on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run leaf_app.py
```

On Linux or macOS, use `python3.11 -m venv .venv` and replace
`.\.venv\Scripts\python.exe` with `.venv/bin/python`. The classifier head is
included. Keras downloads the ImageNet backbone on first use and caches it.
Once installed, Windows users can launch the app with `run_app.bat`.

For a single local image:

```bash
python -m src.leaf_disease predict path/to/leaf.jpg
```

## Model and evaluation

The deployed model combines a frozen MobileNetV2 image encoder with a linear
classifier trained on FieldVitis and PlantVillage. Each source/class pair
gets equal total weight during fitting.

| Two-source model | Correct / tested | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| FieldVitis | 104 / 111 | 93.7% | 90.7% |
| PlantVillage | 808 / 817 | 98.9% | 99.1% |

The single-source baseline scored 97.3% on its FieldVitis split and 35.5%
on PlantVillage. This gap motivated training on both collections.
The two-source results use held-out images from the training collections.
Field performance on a third vineyard remains unmeasured.

- [Data acquisition, splitting and training commands](docs/experiments.md)
- [Two-source class metrics, confusion matrices and test filenames](evaluation/leaf_multisource.json)
- [FieldVitis baseline](evaluation/leaf_disease_baseline.json)
- [External evaluation of the baseline](evaluation/leaf_disease_plantvillage.json)

## Scope and credits

The four-class model always returns one of its known labels. Other diseases,
mixed symptoms and non-leaf photos are outside its evaluated scope.

Data providers: [FieldVitis v2](https://zenodo.org/records/17307846) and
[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset).
Source code is released under the [MIT license](LICENSE).
The original undergraduate grape variety classifier is preserved in
[the original project revision](https://github.com/Saeed-Hosseinzadeh/Grape-Variety-Classification-MobileNetV2/tree/72f2c739917b03cebf952b9df679acb9aa6fad5c).
