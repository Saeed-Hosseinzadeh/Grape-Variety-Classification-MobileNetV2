# Grape Variety Classification via Artificial Neural Networks

## Project Overview

This repository contains an end-to-end deep learning pipeline designed to classify grape varieties using transfer learning and custom neural network optimization. Developed as an undergraduate computer engineering capstone project, the codebase prioritizes a rigorous, production-ready workflow over basic prototyping, ensuring structural modularity, clear separation of concerns, and full reproducibility.

The core architecture leverages a MobileNetV2 backbone optimized through a structured two-stage training strategy:

- **Feature Extraction:** The pretrained backbone weights are frozen, and a custom classification head is trained to capture high-level dataset characteristics without destabilizing ImageNet representations.
- **Partial Fine-Tuning:** A calculated top fraction of the backbone layers is unfrozen and trained alongside the classification head using a highly conservative learning rate, adapting deep morphological features to specific grape varieties.

To meet professional deployment and audit standards, the project includes an Explainable AI (XAI) layer using Grad-CAM for feature activation mapping, alongside a dedicated Streamlit web application for interactive local inference.

The pipeline is trained to classify four distinct grape varieties:

- Asgari
- Yaghooti
- Shahani
- Farangi
## Application Demo
![Grape Variety Classifier Demo](assets/demo.gif)
## Core Technical Features

- **Dual-Stage Optimization:** Structured pipeline shifting from rigid feature extraction to fine-grained partial backbone tuning.
- **Optimized Data Pipeline:** Leverages `tf.data` API implementation with multi-threaded prefetching (`AUTOTUNE`) to eliminate GPU starvation during training.
- **Explainable AI Integration:** Post-hoc interpretability via Grad-CAM to visually validate model attention maps against empirical data.
- **Production Architecture:** Decoupled functional scripts isolating training, evaluation, visual profiling, and command-line inference.
- **Interactive Inference Interface:** A lightweight Streamlit UI bridging raw image uploads to the backend prediction engine.

## Technical Methodology

The pipeline follows a strict mathematical and architectural progression to maximize convergence stability on custom domain datasets:

```text
Input Image (224x224x3)
   |
   v
Augmentation Layer --> Preprocessing (MobileNetV2 Expectation)
   |
   v
MobileNetV2 Backbone (Frozen / Partially Frozen)
   |
   v
Global Average Pooling 2D --> Batch Normalization
   |
   v
Dense Layer (128 units, ReLU) --> Dropout (0.5)
   |
   v
Softmax Output (Num Classes)
```

During Stage 2 (Fine-Tuning), the `FINE_TUNE_FRACTION` hyperparameter determines the precise boundary depth where the backbone layers become trainable. This prevents catastrophic forgetting while allowing low-level filters to adapt to subtle target textures and structures.

## Project Directory Layout

```text
.
├── app.py
├── assets/
│   └── test_grape_1.jpeg
├── dataset/
│   ├── Asgari/
│   ├── Farangi/
│   ├── Shahani/
│   └── Yaghooti/
├── evaluation/
│   ├── confusion_matrix.png
│   ├── gradcam_result.png
│   ├── model_architecture.png
│   └── training_plot_combined.png
├── models/
│   ├── class_names.npy
│   ├── grape_model_finetuned_final.h5
│   └── grape_model_stage1.h5
├── src/
│   ├── evaluate_model.py
│   ├── gradcam.py
│   ├── predict.py
│   ├── train_model.py
│   └── visualize_model.py
├── requirements.txt
├── run_app.bat
└── README.md
```

## Installation & Setup

Clone the repository and install the verified dependency tree within a virtual environment:

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage & Execution

All execution pipelines must be initiated from the root of the project directory.

### 1. Model Training Workflow

To execute the dual-stage training pipeline, build checkpoints, and output performance curves:

```bash
python src/train_model.py
```

Outputs generated: `models/grape_model_stage1.h5`, `models/grape_model_finetuned_final.h5`, `models/class_names.npy`, and `evaluation/training_plot_combined.png`.

### 2. Quantitative Metric Evaluation

To compute statistical performance vectors including precision, recall, F1-score, and export the confusion matrix layout:

```bash
python src/evaluate_model.py
```

Outputs generated: detailed classification report printed to standard output; matrix saved to `evaluation/confusion_matrix.png`.

### 3. Standalone Image Inference (CLI)

To run local batch inference on a target image path using the production weight files:

```bash
python src/predict.py assets/test_grape_1.jpeg
```

### 4. XAI Heatmap Generation

To map spatial activation maps on a target sample to verify feature focus:

```bash
python src/gradcam.py
```

Outputs generated: visual overlay graph located at `evaluation/gradcam_result.png`.

### 5. Graph Architecture Visualization

To render a high-resolution topological map of the combined Keras layers:

```bash
python src/visualize_model.py
```

Outputs generated: `evaluation/model_architecture.png`.

### 6. Interactive Interface Deployment

To spin up the web interface for manual image uploads and real-time visualization:

```bash
streamlit run app.py
```

Alternative for Windows environments: simply double-click or run `run_app.bat`.

## Reproducibility & Compliance Notes

All dependency versions are strictly pinned inside `requirements.txt`. Random state values and training seeds are defined consistently across modules (`SEED = 42`) to guarantee deterministic pipeline execution. Evaluation artifacts are cleanly isolated within the `evaluation/` directory for granular code reviews and audit transparency.

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.
