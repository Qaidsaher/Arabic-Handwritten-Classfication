
# Arabic Handwritten Letters Classification

**Repository type:** Jupyter notebooks (`.ipynb`) — full experimental pipeline for training, evaluating, and inspecting CNN models on a 28-class Arabic handwritten letters dataset.

---

## Table of Contents

- [Arabic Handwritten Letters Classification](#arabic-handwritten-letters-classification)
  - [Table of Contents](#table-of-contents)
  - [Project overview](#project-overview)
  - [Contents / What you will find here](#contents--what-you-will-find-here)
    - [Expected dataset layout](#expected-dataset-layout)
  - [Requirements](#requirements)
  - [Quick start — run the notebooks (Colab / Jupyter)](#quick-start--run-the-notebooks-colab--jupyter)
    - [Option A — Google Colab (fastest)](#option-a--google-colab-fastest)
    - [Option B — Local Jupyter](#option-b--local-jupyter)
  - [Reproducible training (local / remote)](#reproducible-training-local--remote)
  - [Notebooks \& scripts summary](#notebooks--scripts-summary)
  - [Model architectures \& results](#model-architectures--results)
    - [Summary (from notebooks / experiments)](#summary-from-notebooks--experiments)
  - [Evaluation artifacts](#evaluation-artifacts)
  - [Tips to improve \& next steps](#tips-to-improve--next-steps)
  - [License \& contact](#license--contact)
  - [Need a downloadable README.md?](#need-a-downloadable-readmemd)

---

## Project overview

This project implements and compares two convolutional neural networks for classifying **28 Arabic handwritten letters**:

- **AlexNet (adjusted for 32×32 inputs)** — high-capacity model that achieved strong performance in experiments.
- **Simple CNN** — small baseline model for fast iteration.

Notebooks contain complete pipelines: data loading, preprocessing and augmentation, model definition, training loops, callbacks, evaluation (classification reports & confusion matrices), and inference examples.

---

## Contents / What you will find here

- `notebooks/` — primary Jupyter notebooks (training, evaluation, exploratory analysis).  
- `dataset/` — **NOT** included. Place your `train/` and `test/` folders here (see expected structure below).  
- `src/` — (optional) helper Python modules extracted from notebooks (if provided).  
- `checkpoints/` — saved model weights (place your trained `.h5` / `.pth` files here).  
- `results/` — generated reports, confusion matrices, and metrics CSVs.  
- `README.md` — this file.

### Expected dataset layout

```
dataset/
├─ train/
│  ├─ alef/   (480 images)
│  ├─ beh/    (480 images)
│  └─ ...
└─ test/
   ├─ alef/   (120 images)
   ├─ beh/    (120 images)
   └─ ...
```

Images must be organized by class subfolders (compatible with `flow_from_directory` style pipelines).

---

## Requirements

This repository uses Jupyter notebooks. Two common environments:

1. **Google Colab (recommended, quick GPU)**  
2. **Local environment (virtualenv / conda + GPU if available)**

Minimal Python packages (example `requirements.txt`):

```
numpy
pandas
scikit-learn
matplotlib
seaborn
opencv-python
tensorflow>=2.6
tqdm
pyyaml
```

If you use PyTorch versions of notebooks, replace `tensorflow` with `torch torchvision`.

---

## Quick start — run the notebooks (Colab / Jupyter)

### Option A — Google Colab (fastest)

1. Upload the `notebooks/` folder to your Google Drive (or open the notebook directly if hosted).
2. Open the notebook in Colab.
3. Mount Drive (if dataset/checkpoints are in Drive):
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
4. Install requirements (if needed):
   ```bash
   !pip install -r /content/drive/MyDrive/path/to/requirements.txt
   ```
5. Update dataset path variables in the notebook to point to `/content/drive/MyDrive/...` or upload dataset into session.
6. Run notebook cells in order: data → model → training → evaluation.

### Option B — Local Jupyter

1. Create & activate virtualenv / conda env.
2. Install requirements: `pip install -r requirements.txt`.
3. Start Jupyter: `jupyter lab` or `jupyter notebook`.
4. Open the notebook and run cells sequentially.

---

## Reproducible training (local / remote)

Notebooks include training loops using Keras/TensorFlow `Model.fit` with:
- Adam optimizer (lr=1e-4)
- Categorical cross-entropy
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

**Example command to convert a notebook to a script (optional):**

```bash
jupyter nbconvert --to script notebooks/train_alexnet.ipynb
python notebooks/train_alexnet.py
```

> Running the extracted script may require small edits to convert notebook-specific paths and magic commands into plain Python.

---

## Notebooks & scripts summary

- `notebooks/00_data_exploration.ipynb` — dataset checks, class distribution, sample images.
- `notebooks/01_preprocessing_and_augmentation.ipynb` — Image resize, augmentation pipeline (rescale, rotation ±15°, shifts, shear, zoom), generator setup.
- `notebooks/02_alexnet_training.ipynb` — adjusted AlexNet architecture, training loop, logs, and saving best weights.
- `notebooks/03_simple_cnn_training.ipynb` — lightweight CNN baseline and training.
- `notebooks/04_evaluation.ipynb` — load checkpoints, compute classification reports, plot confusion matrices and per-class metrics.
- `notebooks/05_inference_and_examples.ipynb` — sample inference pipeline and demonstration.

---

## Model architectures & results

### Summary (from notebooks / experiments)
- **AlexNet (adjusted)** — Validation accuracy **≈ 94.67%**, validation loss **≈ 0.1754**. High per-class precision/recall; overall F1 ≈ 0.95.
- **Simple CNN** — Validation accuracy **≈ 36.73%**, validation loss **≈ 2.2178**. Underperforms relative to AlexNet.

Full per-class classification reports and confusion matrices are saved in the `results/` folder by the evaluation notebook.

---

## Evaluation artifacts

When you run `notebooks/04_evaluation.ipynb`, it will produce and save:
- `results/alexnet_classification_report.csv`
- `results/alexnet_confusion_matrix.png`
- `results/simplecnn_classification_report.csv`
- `results/training_logs_alexnet.csv`

These files are helpful to inspect per-class performance and to compare models.

---

## Tips to improve & next steps

- Try transfer learning with pre-trained backbones (ResNet, EfficientNet) adapted to grayscale or upsampled inputs.
- Use class-specific augmentation if some letters are commonly confused.
- Ensemble multiple trained checkpoints for more robust predictions.
- Increase dataset size or clean noisy labels for problematic classes.
- Apply cross-validation to validate generalization.

---

## License & contact

- **License:** MIT (or choose your preferred license). Add an appropriate `LICENSE` file.
- **Author:** Saher Qaid (replace with your name if different)
- **Contact:** open an issue in this repository or email `saherqqaid2020@gmail.com`.

---

## Need a downloadable README.md?

I've saved this README so you can download it directly. If you'd like, I can also:
- Generate `requirements.txt`
- Convert notebooks to runnable Python scripts
- Produce a ready-to-run Colab link (with dataset placeholders)
- Create `train.py` and `evaluate.py` boilerplate compatible with these notebooks

Tell me which additional artifact you want and I'll generate it.

