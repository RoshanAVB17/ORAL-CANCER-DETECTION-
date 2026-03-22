# 🦷 Oral Cancer Detection — End-to-End Deep Learning Pipeline

> ⚠️ **Disclaimer:** This is a research/educational tool only. Not intended for clinical use. Always consult a qualified medical professional.

## Overview

An end-to-end AI pipeline for oral cancer screening from images. It combines a fine-tuned **EfficientNet-B4** classifier, **Grad-CAM** visual explainability, and a **Google Gemini LLM** for clinical summary generation — all wrapped in a **Gradio** web UI.

---

## Pipeline

| Step | Description |
|------|-------------|
| 1 | Install dependencies |
| 2 | Download & prepare dataset (Kaggle oral cancer dataset) |
| 3 | Train EfficientNet-B4 classifier (fine-tuned) |
| 4 | Evaluate model — accuracy, confusion matrix, ROC curve |
| 5 | Grad-CAM heatmap visualisation |
| 6 | LLM clinical summary via Google Gemini (free tier) |
| 7 | Gradio web UI — upload image → prediction → summary |

---

## Model Architecture

- **Backbone:** EfficientNet-B4 (pretrained on ImageNet via `timm`)
- **Classifier head:** Dropout(0.4) → Linear(feat_dim, 256) → ReLU → Dropout(0.3) → Linear(256, 2)
- **Classes:** `cancer`, `non_cancer`
- **Input size:** 224×224 RGB
- **Training:** AdamW optimizer, CosineAnnealingLR scheduler, weighted CrossEntropyLoss, early stopping (patience=4)

---

## Features

- **Grad-CAM** heatmap overlay to highlight regions influencing the prediction
- **LLM clinical summary** using Gemini 1.5 Flash (falls back to a template if no API key is set)
- **Patient metadata** input: age, sex, symptoms, risk factors (tobacco, alcohol, HPV, prior lesions, family history)
- **Gradio UI** with public shareable link (`share=True`)

---

## Dataset

Uses the [Kaggle oral cancer dataset](https://www.kaggle.com/datasets/zaidpy/oral-cancer-lips-and-tongue-images).

**To use Kaggle data:**
1. Go to https://www.kaggle.com/settings → API → Create New Token → download `kaggle.json`
2. Set `USE_KAGGLE = True` in Cell 3 and upload `kaggle.json` when prompted

**Demo mode (default):** Set `USE_KAGGLE = False` — generates synthetic placeholder images automatically.

Data is split 70% train / 15% val / 15% test.

---

## Setup & Usage

### Runtime
Run on **Google Colab** with a **T4 GPU**:
> Runtime → Change runtime type → T4 GPU

### Install dependencies
```bash
pip install torch torchvision torchaudio timm opencv-python-headless \
    matplotlib seaborn scikit-learn pillow kaggle gradio google-generativeai
```

### LLM Setup (optional)
Get a free Gemini API key at https://aistudio.google.com/apikey and set it in Cell 10:
```python
GEMINI_API_KEY = 'your_key_here'
```

### Run
Execute all cells in order in `Copy_of_oral_cancer_detection.ipynb` or run `copy_of_oral_cancer_detection.py`.

---

## Output

- `best_oral_cancer_model.pth` — best checkpoint saved during training
- `oral_cancer_model_final.pth` — final exported model weights
- `model_config.json` — architecture config and class labels

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Deep learning | PyTorch, timm |
| Explainability | Grad-CAM (custom) |
| Data augmentation | torchvision.transforms |
| Evaluation | scikit-learn |
| LLM summary | Google Generative AI (Gemini 1.5 Flash) |
| Web UI | Gradio |
| Visualisation | Matplotlib, Seaborn, OpenCV |

---

## Project Structure

```
oral cancer detection/
├── Copy_of_oral_cancer_detection.ipynb   # Colab notebook
├── copy_of_oral_cancer_detection.py      # Python script version
└── Readme.MD
```
