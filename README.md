# Acute Lymphoblastic Leukemia (ALL) Image Classification

This project builds a deep learning pipeline to **classify peripheral blood smear images** related to **Acute Lymphoblastic Leukemia (ALL)**.

The following architectures are compared:

- **AlexNet**  
- **ResNet18**  
- **Vision Transformer Base (ViT-Base)**  
- **Swin Transformer Tiny (Swin-Tiny)**  

The pipeline and results are aligned with the paper:

> *Comparative Analysis of AlexNet, ResNet18, ViT-Base, and Swin-Tiny for Acute Lymphoblastic Leukemia Classification on Peripheral Blood Smear Images*  
> by Dimas Pasha Akrilian et al.

---

## 1. Background

Conventional ALL diagnosis still relies heavily on **microscopic examination of peripheral blood smears** by hematology experts. This procedure:

- is time-consuming,  
- depends strongly on the observer’s experience,  
- can lead to **inconsistent results** between observers.

With **deep learning**, image classification can be:

- automated,  
- made more consistent,  
- used as a **decision-support tool** for clinicians and hematologists.

This project explores both **CNN-based** and **Transformer-based** architectures for ALL image classification.

---

## 2. Dataset

- **Source**: Public ALL peripheral blood smear image dataset (e.g. Kaggle / research repositories).  
- **Image type**: Peripheral blood smear (PBS) images.  
- **Total images**: ≈3,000+ images.  
- **Patients**: Dozens of unique patients (each patient contributes multiple images).  
- **Variant used**: **Original images (without explicit cell segmentation)**.

### Classes

Four cell-related labels are used:

- `Benign`  
- `Early`  
- `Pre`  
- `Pro`  

The **original (unsegmented)** variant is chosen to keep **full visual context** (background, staining variation, artifacts, etc.), closer to real-world laboratory conditions.

---

## 3. Project Objectives

1. **Compare the performance** of four popular deep learning architectures (AlexNet, ResNet18, ViT-Base, Swin-Tiny) on ALL image classification.  
2. Evaluate the effect of:
   - **Stain normalization**,  
   - **Hematology-aware data augmentation**,  
   - **Class-imbalance handling**,  
   - **Automatic hyperparameter tuning (Optuna or similar)**.  
3. Provide an **empirical summary** of the strengths and weaknesses of CNNs vs. Transformers for peripheral blood smear images.

---

## 4. Methodology

### 4.1. Data Split: Stratified Group Holdout

To avoid **data leakage across patients**, splitting is done at **patient level**:

- All images from a single patient go **only to train OR validation**, never both.  
- The split is **stratified by class** to maintain similar class proportions in train and validation.

This makes the evaluation closer to real deployment, where the model sees **new patients**, not just new images.

---

### 4.2. Preprocessing & Stain Normalization

Main preprocessing steps:

1. Resize images to a fixed size, usually `224 × 224` pixels.  
2. Convert to **RGB 3-channel** if needed.  
3. Normalize pixel values using **ImageNet statistics** (mean & std).  
4. Apply **stain normalization** (e.g. Reinhard-based) to:

   - Reduce color variation due to different staining conditions,  
   - Make the color distribution more consistent across slides and labs.

---

### 4.3. Hematology-Aware Data Augmentation

Augmentations are designed so they **do not change the semantic meaning of the cell morphology**.

Typical transforms:

- Small random rotations,  
- Horizontal & vertical flips,  
- Random rescaled crops with limited scale,  
- Light brightness & contrast adjustments,  
- Mild Gaussian blur (to mimic focus variation in microscopy).

Optionally, augmentation strength can be scheduled:

- **Early epochs**: medium/strong augmentation → encourage robustness.  
- **Later epochs**: milder augmentation → let the model better fit the “cleaner” distribution.

---

### 4.4. Class Imbalance Handling

The dataset is **imbalanced** (some classes have many more images than others).

Strategies used:

- **Class-weighted loss**  
  - Loss gives higher weight to minority classes.  

- **Weighted Random Sampler**  
  - Ensures each mini-batch contains a more balanced mix of classes.  

- Experimentation with different loss functions:
  - **Cross-Entropy with class weights**,  
  - **Focal Loss / Class-Balanced Focal Loss**,  
  - **Balanced Softmax** (especially useful for transformer models).

The goal is to improve sensitivity on minority classes without overfitting to noise.

---

### 4.5. Hyperparameter Tuning

Automatic hyperparameter search (e.g. **Optuna**) is used per architecture.

Typical parameters tuned:

- Learning rate,  
- Weight decay,  
- Batch size,  
- Optimizer & scheduler configuration,  
- Dropout or stochastic depth (for Transformers).

The **validation macro F1-score** is used as the main optimization objective.

---

### 4.6. Model Architectures

All models start from **ImageNet-pretrained weights**, then the final classification head is replaced by a **4-class** classifier (`Benign`, `Early`, `Pre`, `Pro`).

#### AlexNet

- Classic convolutional neural network.  
- Relatively shallow compared to modern architectures.  
- Serves as a **baseline** for CNN performance.

#### ResNet18

- CNN with **residual connections**.  
- Deeper and more stable training than AlexNet.  
- Good at capturing **morphological details** of cells.

#### ViT-Base (Vision Transformer)

- Treats an image as a sequence of **patch tokens**.  
- Uses global **self-attention** to model long-range dependencies.  
- Strong at capturing global structure and context in blood smear images.

#### Swin Transformer Tiny (Swin-Tiny)

- Hierarchical Vision Transformer with **shifted window attention**.  
- Efficiently models both local and global context.  
- Often achieves strong performance with relatively low computational cost.

---

### 4.7. Training Procedure

Common configuration:

- **Optimizer**: AdamW  
- **Scheduler**: Warmup + Cosine LR decay (or similar)  
- **Mixed Precision**: Automatic Mixed Precision (AMP) to speed up training  
- **Early Stopping**: Based on validation macro F1  

Transformer-specific tricks:

- **Layer-wise Learning Rate Decay (LLRD)**: smaller LR for lower layers, larger LR for the head.  
- **Exponential Moving Average (EMA)** of weights: stabilizes evaluation.  
- Balanced loss functions to correct class imbalance.

Example (illustrative) training settings:

| Model      | Epochs | Batch Size | Learning Rate |
|-----------|--------|-----------:|---------------|
| AlexNet   | 10     | 32         | 3e-4          |
| ResNet18  | 10     | 32         | 3e-4          |
| ViT-Base  | 8      | 16         | 1.3e-4        |
| Swin-Tiny | 8      | 16         | 1.3e-4        |

(Adjust according to GPU memory and final tuning results.)

---

## 5. Main Results

### 5.1. Performance Comparison (Illustrative)

A typical result summary (example):

| Model      | Type               | Validation Accuracy | Macro F1-score |
|-----------|--------------------|--------------------:|---------------:|
| AlexNet   | CNN (classic)      | 0.92–0.93           | 0.94–0.95      |
| ResNet18  | CNN (residual)     | 0.96+               | 0.97–0.98      |
| ViT-Base  | Vision Transformer | ≈0.99               | ≈0.95+         |
| Swin-Tiny | Swin Transformer   | ≈0.99+              | ≈0.99          |

Key observations:

- All models reach **high accuracy**, but  
- **ResNet18 and Transformer models** clearly outperform AlexNet.  
- **Swin-Tiny** typically achieves the **best overall performance**, with near-perfect macro F1.

---

### 5.2. Confusion Matrix Insights

From the confusion matrices (per model):

- **AlexNet**  
  - Misclassifications mostly between **Benign ↔ Early** and **Pre ↔ Early**.  

- **ResNet18**  
  - Better separation between classes; very strong performance on `Pro` class.  

- **ViT-Base**  
  - Often produces an almost perfectly diagonal confusion matrix.  

- **Swin-Tiny**  
  - Near-perfect predictions with extremely few misclassifications.

These patterns show that **more advanced architectures** capture subtle morphological differences between leukemia stages more effectively.

---

## 6. How to Run the Project

> Adjust paths and filenames according to your repository layout.

### 6.1. Environment Setup

```bash
# Example using conda
conda create -n all-classification python=3.10
conda activate all-classification

# Install dependencies
pip install -r requirements.txt
