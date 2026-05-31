# 🖼️ Image Reconstruction Under Corruption

> Reconstructing clean images from heavily corrupted inputs using an ensemble of UNet and ResUNet with Test Time Augmentation (TTA) — built for a Kaggle prediction competition.

---

## 📌 Problem Statement

Given corrupted images (with degradations like masking, noise, blur, geometric distortions, and more applied in random combinations), the goal is to reconstruct the corresponding clean images as accurately as possible.

- **Input:** Corrupted RGB image
- **Output:** Reconstructed clean image (submitted as flattened pixel values in CSV format)
- **Evaluation Metric:** Mean Squared Error (MSE) — lower is better
- **Competition Duration:** Apr 17, 2026 – Apr 19, 2026

---

## 🧠 Approach

### Architecture: Ensemble of UNet + ResUNet

Two encoder-decoder models are trained independently and their predictions are averaged at inference time.

#### UNet

- 3-level encoder with Conv → BatchNorm → ReLU blocks
- MaxPool2d downsampling
- Skip connections from encoder to decoder
- ConvTranspose2d upsampling
- ~7M parameters

#### ResUNet

- Same encoder-decoder structure as UNet
- Adds Residual Blocks at each level (`x + F(x)`)
- Better gradient flow, more stable training
- ~8M parameters

### Loss Function

```python
Loss = MSE(pred, target) + 0.1 × L1(pred, target)
```

Combined MSE + L1 penalizes both large errors and pixel-level deviations.

### Training Configuration

| Component | Value |
|------------|---------|
| Optimizer | AdamW (lr=1e-3, wd=1e-4) |
| Scheduler | CosineAnnealingLR (T_max=50) |
| Early Stopping | Patience = 7 epochs |
| Batch Size | 64 |
| Train/Val Split | 90% / 10% |
| Max Epochs | 50 |

### Test Time Augmentation (TTA)

At inference, each image is passed through 4 augmented variants per model (original, horizontal flip, vertical flip, both flips), producing **8 total predictions** that are averaged for the final output.

```python
ensemble_pred = (
    UNet(x) +
    UNet(hflip(x)) +
    UNet(vflip(x)) +
    UNet(hvflip(x)) +
    ResUNet(x) +
    ResUNet(hflip(x)) +
    ResUNet(vflip(x)) +
    ResUNet(hvflip(x))
) / 8
```

---

## 📁 Repository Structure

```text
image-reconstruction-under-corruption/
│
├── notebook.ipynb          # Full training + inference notebook (Kaggle)
└── README.md               # Project documentation
```

> **Note:** Competition dataset and generated submission files are not included in this repository. The notebook creates the final `submission.csv` during runtime when executed with the Kaggle competition dataset.

---

## ⚙️ Data Setup

This project uses the competition dataset from Kaggle.

To run locally:

1. Download the dataset from the competition page.
2. Place files in the following structure:

```text
Datasets/
├── train.csv
├── train_corrupt/
├── train_clean/
└── test_corrupt/
```

---

## 🚀 How to Run

### On Kaggle (Recommended — Free GPU)

1. Upload `notebook.ipynb` to Kaggle
2. Attach the competition dataset
3. Enable GPU accelerator
4. Run all cells

### Locally

```bash
pip install torch torchvision pillow pandas matplotlib
jupyter notebook notebook.ipynb
```

---

## 🛠️ Tech Stack

- **Framework:** PyTorch
- **Libraries:** NumPy, Pandas, Pillow, Matplotlib, torchvision
- **Platform:** Kaggle (GPU — CUDA)
- **Python:** 3.x

---

## 📊 Results

| Model | Approach |
|---------|------------|
| UNet | Standalone |
| ResUNet | Standalone |
| **Ensemble** | **UNet + ResUNet + TTA** |

The ensemble with TTA consistently outperformed individual models by reducing variance in predictions across diverse corruption types.

---

## 🔍 Key Learnings

- Residual connections (ResUNet) improve training stability on restoration tasks compared to vanilla UNet
- Combined MSE + L1 loss gives sharper reconstructions than MSE alone
- TTA with flipping is a simple but effective way to boost performance without retraining
- Model ensembling reduces noise in predictions, especially on unseen corruption patterns

---

## 👩‍💻 Author

**Anjali Dogra**  
B.Sc. Programming & Data Science, IIT Madras

- GitHub: https://github.com/anjalidogra01
- LinkedIn: https://linkedin.com/in/anjali-dogra
