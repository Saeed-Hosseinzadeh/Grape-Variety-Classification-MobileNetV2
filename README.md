# 🍃 Grape Leaf Disease Classifier

**Can a grape leaf classifier recognize disease when the image source changes?**
A MobileNetV2 baseline scored 97.3% on its original FieldVitis split, then
35.5% on PlantVillage. This project investigates that gap and packages the
two-source model in a Persian-language app you can try with your own photo.

[▶ Demo](#demo) · [📊 Results](#results) · [⚙ Installation](#installation) · [🗂 Project structure](#structure) · [Experiment guide](docs/experiments.md)

<a id="demo"></a>
## 🎬 See the model in action

![Four held-out grape leaf photos with model predictions, scores and reference labels](assets/leaf-demo/predictions.gif)

Each frame shows an actual prediction from the published classifier on one
held-out PlantVillage photo. Run the app and choose **نمونه‌های آزمون**
to replay all four examples, or **تصویر من** to upload your own.
The model score is uncalibrated. [Image provenance and recorded outputs](assets/leaf-demo/examples.json)

<a id="installation"></a>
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

<a id="results"></a>
## 📊 Model and evaluation

The deployed model combines a frozen MobileNetV2 image encoder with a linear
classifier trained on FieldVitis and PlantVillage. Each source/class pair
gets equal total weight during fitting.

| Two-source model | Correct / tested | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| FieldVitis | 104 / 111 | 93.7% | 90.7% |
| PlantVillage | 808 / 817 | 98.9% | 99.1% |

![Confusion matrices for FieldVitis and PlantVillage](assets/leaf-demo/confusion.png)

Cells show image counts; shading shows the fraction of each reference class.
The two-source model missed one of eight black-rot leaves on FieldVitis and
five of 280 Esca leaves on PlantVillage.
The two-source results use held-out images from the training collections.
Field performance on a third vineyard remains unmeasured.

- [Data acquisition, splitting and training commands](docs/experiments.md)
- [Two-source class metrics, confusion matrices and test filenames](evaluation/leaf_multisource.json)
- [FieldVitis baseline](evaluation/leaf_disease_baseline.json)
- [External evaluation of the baseline](evaluation/leaf_disease_plantvillage.json)

<a id="structure"></a>
## 🗂 Project structure

```text
leaf_app.py                        Persian Streamlit interface
src/
  leaf_disease.py                  Image preprocessing, baseline fitting and CLI prediction
  evaluate_leaf_external.py        Frozen baseline evaluation on PlantVillage
  train_leaf_multisource.py        Two-source training and per-source evaluation
models/leaf_multisource.npz        Classifier coefficients used by the app
assets/leaf-demo/                  Demo GIF, sample leaves and confusion matrices
evaluation/leaf_multisource.json   Held-out files, class metrics and confusion matrices
docs/experiments.md                Dataset setup, splits and reproduction commands
tests/test_leaf_demo.py            Prediction and interactive demo regression checks
```

Run `python -m unittest discover -s tests -v` in the project environment to
replay the four predictions and exercise the sample selector.

## 🔬 What to validate next

The most informative next test is a locked set of phone photos from a third
vineyard, labeled by a plant specialist. Group images by vine and collection
date before splitting. Track missed disease cases alongside false alarms.
A separate calibration set containing unrelated leaves and mixed symptoms
would support evaluating when the app should withhold a prediction.

## Scope and credits

The four-class model always returns one of its known labels. Other diseases,
mixed symptoms and non-leaf photos are outside its evaluated scope.

Data providers: [FieldVitis v2](https://zenodo.org/records/17307846) and
[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset).
Source code is released under the [MIT license](LICENSE).
The original undergraduate grape variety classifier is preserved in
[the original project revision](https://github.com/Saeed-Hosseinzadeh/Grape-Variety-Classification-MobileNetV2/tree/72f2c739917b03cebf952b9df679acb9aa6fad5c).

Demo photos are credited to the PlantVillage collection (Mohanty, Hughes and Salathé). [Original study](https://doi.org/10.3389/fpls.2016.01419)
