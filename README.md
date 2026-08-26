# ShiftGuard10: Robust Image Classification Challenge

A robust image classification pipeline for the **imbalanced CIFAR-10** dataset, designed to handle class imbalance and distribution shift while maintaining strong performance across all 10 categories: `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, and `truck`.

The pipeline combines advanced data augmentation, a **ResNet9** architecture enhanced with **Squeeze-and-Excitation (SE)** attention blocks, and an ensemble inference strategy using **Stratified K-Fold** cross-validation and **Test-Time Augmentation (TTA)**.

## Results

| Metric | Score |
|---|---|
| Public leaderboard score | 0.758 |
| Internal validation accuracy | ~96% |
| Macro-average F1 (validation) | 0.97 |
| Ensemble macro F1 (5-fold CV) | 0.7954 |
| Best fold (Fold 3) F1 | 0.8085 |
| Worst fold (Fold 2) F1 | 0.7851 |

Fold-wise F1 scores show a limited spread (0.7851–0.8085), indicating stable generalization across data partitions with no significant overfitting to any single fold.

## Pipeline Overview

### 1. Preprocessing & Data Augmentation
- **Normalization**: per-channel mean `(0.4914, 0.4822, 0.4465)` and std `(0.2023, 0.1994, 0.2010)`.
- **Geometric transforms**: `RandomCrop` (32×32 with padding), `RandomHorizontalFlip`, `RandomRotation` (±15°), `RandomAffine`.
- **Photometric transforms**: `ColorJitter` (brightness/contrast/saturation/hue), `RandomGrayscale`.
- **Regularization**:
  - `RandomErasing` (50% probability) — masks random rectangular patches to encourage reliance on global context.
  - **Mixup** — trains on convex combinations of image/label pairs to smooth decision boundaries and reduce overconfidence.
- **Class imbalance handling**:
  - `WeightedRandomSampler` for balanced batch composition.
  - Class-weighted cross-entropy loss to penalize minority-class (e.g., `truck`, `ship`) misclassification more heavily.

### 2. Model Architecture — ResNet9 + SE
A ResNet9-style backbone with Squeeze-and-Excitation blocks inserted into every convolutional block for channel-wise feature recalibration.

| Layer | Operation | Channels | Output |
|---|---|---|---|
| Input | Image | 3 | 32×32 |
| Conv Block 1 | Conv + BN + ReLU + SE | 64 | 32×32 |
| Conv Block 2 | Conv + BN + ReLU + SE + MaxPool | 128 | 16×16 |
| Residual Block 1 | 2×(Conv + BN + ReLU + SE) | 128 | 16×16 |
| Conv Block 3 | Conv + BN + ReLU + SE + MaxPool | 256 | 8×8 |
| Conv Block 4 | Conv + BN + ReLU + SE + MaxPool | 512 | 4×4 |
| Residual Block 2 | 2×(Conv + BN + ReLU + SE) | 512 | 4×4 |
| Global Pool | Adaptive AvgPool | 512 | 1×1 |
| Classifier | Flatten + Dropout(0.2) + FC | 10 | 1×1 |
| Output | Softmax | 10 | 10 classes |

### 3. Training Strategy
- **Optimizer**: Adam
- **LR Schedule**: `OneCycleLR` with a max learning rate of `1.2e-3`
- **Cross-validation**: 5-fold Stratified K-Fold
- **Inference**: Test-Time Augmentation (10 augmentation passes per fold), with predictions averaged across all folds and TTA passes to form the final ensemble prediction.

## Repository Structure

```
.
├── data/                  # CIFAR-10 dataset (raw / processed)
├── notebooks/             # Exploratory analysis & experiments
├── src/
│   ├── augmentation.py    # Transform pipeline, Mixup, RandomErasing
│   ├── sampler.py         # WeightedRandomSampler & class-weight utils
│   ├── model.py           # ResNet9-SE architecture
│   ├── train.py           # K-Fold training loop
│   ├── inference.py       # TTA + ensemble prediction
│   └── utils.py           # Metrics, logging, checkpointing
├── checkpoints/           # Saved fold weights
├── requirements.txt
├── report/                # Paper / write-up (LaTeX source, PDF)
└── README.md
```

## Getting Started

### Requirements
```bash
pip install -r requirements.txt
```
Core dependencies: `torch`, `torchvision`, `numpy`, `scikit-learn`, `tqdm`.

### Training
```bash
python src/train.py --epochs 40 --folds 5 --max-lr 1.2e-3
```

### Inference (K-Fold Ensemble + TTA)
```bash
python src/inference.py --checkpoints checkpoints/ --tta-steps 10
```

## Future Work
- Larger backbone architectures
- Label smoothing
- Self-supervised pretraining to improve discrimination on ambiguous class pairs (e.g., `cat` vs. `dog`)

## Team — Group 13

| Name | Roll No. | Email |
|---|---|---|
| Anmol Gupta | 230156 | anmolg23@iitk.ac.in |
| Dhruv Pratap Singh | 230367 | dhruvps23@iitk.ac.in |
| Pratik Kumar | 230781 | pratikk23@iitk.ac.in |
| Sajag Masane | 230896 | msajag23@iitk.ac.in |
| Vedant Dilip Bansod | 231130 | vedantdb23@iitk.ac.in |

## References
1. CIFAR-10 Dataset — Krizhevsky, 2009
2. Deep Residual Learning for Image Recognition (ResNet) — He et al., 2016
3. mixup: Beyond Empirical Risk Minimization — Zhang et al., 2018
4. Batch Normalization — Ioffe & Szegedy, 2015
5. Squeeze-and-Excitation Networks — Hu et al., 2018
6. Dropout: A Simple Way to Prevent Neural Networks from Overfitting — Srivastava et al., 2014
7. Random Erasing Data Augmentation — Zhong et al., 2020
8. K-Fold Cross-Validation
9. Class Imbalance handling in deep learning classification
