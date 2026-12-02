# Training and evaluation

## Data

Download [FieldVitis v2](https://zenodo.org/records/17307846) to
`disease_data/fieldvitis.zip` (MD5 `3bf223ea8d83ce8ca73ef59585d61b12`).
It contains 555 images, assembled from several earlier collections.
Obtain the original PlantVillage repository with its leaf identifiers:

```bash
git clone --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git disease_data/plantvillage
git -C disease_data/plantvillage checkout 7f7ecc7e1eaca78107e3affe7cb5abd9427e139a
git -C disease_data/plantvillage sparse-checkout set raw/color/Grape___Black_rot "raw/color/Grape___Esca_(Black_Measles)" "raw/color/Grape___Leaf_blight_(Isariopsis_Leaf_Spot)" raw/color/Grape___healthy
```

Consult each provider's terms and attribution requirements before redistributing
images. The repository ships trained classifier coefficients and evaluation
manifests. Source images are obtained separately.

## Reproduce the experiments

Run these commands from the project root after installing the dependencies.

```bash
python -m src.leaf_disease train
python -m src.evaluate_leaf_external
python -m src.train_leaf_multisource
```

1. The baseline uses 444 FieldVitis images for fitting and 111 for testing.
   The split is stratified by class. Exact duplicate model inputs are filtered.
2. External evaluation scores that frozen baseline on 4,062 PlantVillage
   images. No identical preprocessed images were excluded in this run.
3. Two-source training reuses the FieldVitis split. Within each PlantVillage
   class it holds out 20% of groups using seed 42. A unique matching leaf-map
   identifier defines a group when available; other photos use filename
   groups. Each source/class combination receives equal total fitting weight.
   The test files and class metrics are recorded separately by source.

## Architecture and interpretation

Both classifiers use EXIF correction, RGB conversion and aspect-preserving
padding to 224 × 224 pixels. MobileNetV2 normalization is applied once.
Frozen ImageNet MobileNetV2 with global average pooling produces 1,280
features. A multinomial logistic regression head supplies the four scores.
The UI shows the highest softmax score. Calibration and rejection of
unrelated images have not been evaluated.

The PlantVillage benchmark informed the choice to train on both sources.
Scores from the two-source experiment describe held-out images from known
collections. Vineyard, season and camera generalization require a separate
field collection. Near duplicates and unidentified views of the same leaf
can still inflate performance. FieldVitis has only eight black-rot test images.
