# Facial Emotion Recognition on FER2013+ Using a Hybrid Deep Learning Model

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **HybridFER**: A deep learning framework combining **Spatial Transformer Networks (STN)**, **ConvNeXt residual blocks**, **Squeeze-and-Excitation (SE) channel attention**, and **Multi-head Self-Attention with Auxiliary Loss** for robust facial emotion recognition on FER2013+.

---

## 📌 Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Dataset](#dataset)
- [Experimental Results](#experimental-results)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Authors & Acknowledgments](#authors--acknowledgments)

---

## 🌟 Overview
Facial emotion recognition (FER) in real-world scenarios suffers from challenges like head pose variation, subtle expression changes, illumination shifts, and dataset class imbalance. 

**HybridFER** addresses these challenges through a unified hybrid architecture:
1. **Histogram Equalization**: Enhances subtle facial landmarks, furrows, and texture contrast.
2. **Spatial Transformer Network (STN)**: Dynamically aligns and normalizes facial geometric orientations.
3. **Hierarchical ConvNeXt Blocks**: Captures localized, hierarchical representations with modern depthwise separable convolutions and LayerScale.
4. **Squeeze-and-Excitation (SE)**: Recalibrates channel-wise feature importance.
5. **Multi-Head Self-Attention**: Models global facial context across distant regions (e.g., eyes and mouth).
6. **Auxiliary Attention Regularization**: Jointly maximizes entropy and minimizes sparsity across attention maps.
7. **Combined Loss**: Integrates Focal Loss ($\gamma = 2.0$) with Label Smoothing ($\epsilon = 0.1$) to handle class imbalance and prevent overconfident predictions.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A["Input Image (1x48x48 Grayscale)"] --> B["Histogram Equalization & Augmentation"]
    B --> C["Spatial Transformer Network (STN)"]
    C --> D["Initial Conv Block (7x7, 64 channels)"]
    
    subgraph Stage1 ["Stage 1"]
        D --> E["ConvNeXt Blocks (64 dim)"]
        E --> F["Squeeze-and-Excitation (SE)"]
        F --> G["Multi-Head Self-Attention"]
        G --> H["Downsampling (Conv 2x2, stride 2)"]
    end

    subgraph Stage2 ["Stage 2"]
        H --> I["ConvNeXt Blocks (128 dim)"]
        I --> J["Multi-Head Self-Attention"]
        J --> K["Squeeze-and-Excitation (SE)"]
        K --> L["Downsampling (Conv 2x2, stride 2)"]
    end

    subgraph Stage3 ["Stage 3"]
        L --> M["ConvNeXt Blocks (256 dim)"]
        M --> N["Multi-Head Self-Attention"]
        N --> O["Squeeze-and-Excitation (SE)"]
    end

    O --> P["Dual Global Pooling (AvgPool + MaxPool -> 512)"]
    P --> Q["Emotion Specific Attention (ESA)"]
    Q --> R["Linear Classifier (8 Classes)"]
    
    G -.-> AUX["Auxiliary Attention Loss (Entropy + Sparsity)"]
    J -.-> AUX
    N -.-> AUX
```

---

## 📊 Experimental Results

Trained on the **FER2013+** benchmark with the **AdamW** optimizer ($lr = 10^{-3}$, weight decay $= 0.05$) and **Cosine Annealing** scheduler over 30 epochs:

### Per-Class Accuracy on Test Set

| Emotion Class | Test Accuracy (%) |
|:--------------|:------------------|
| **Happy**     | 66.00%            |
| **Fear**      | 64.00%            |
| **Surprise**  | 62.00%            |
| **Angry**     | 58.00%            |
| **Neutral**   | 46.00%            |
| **Sad**       | 30.00%            |
| **Disgust**   | 28.00%            |
| **Contempt**  | 12.00%            |
| **Overall**   | **45.75%**        |

---

## 📁 Project Structure

```
├── data.py              # FER2013Plus dataset loader, majority voting, transforms
├── model.py             # HybridFERModel architecture, STN, ConvNeXt, Attention
├── train_eval.py        # CombinedLoss (Focal + Label Smoothing), training & eval loops
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
└── .gitignore           # Git ignore configurations
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/NikhileshKasthuri/facial-emotion-recognition-using-deep-learning.git
cd facial-emotion-recognition-using-deep-learning
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Dataset Setup
Download the **FER2013+** dataset and place it under the `archive (1)/FER2013Plus` folder structured as follows:
```
archive (1)/
└── FER2013Plus/
    ├── Images/
    │   ├── FER2013Train/
    │   └── FER2013Test/
    └── Labels/
        ├── FER2013Train/label.csv
        └── FER2013Test/label.csv
```

---

## 🚀 Usage

### Train and Evaluate the Model
```bash
python train_eval.py
```

### Monitor Training with TensorBoard
```bash
tensorboard --logdir=runs/fer_experiment
```

---

## 👥 Authors
- **Kasthuri Nikhilesh** ([@NikhileshKasthuri](https://github.com/NikhileshKasthuri))
- **Maligi Thanuj Kumar**
- **Munagala JayaVardhan**

*Department of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Bangalore, India*

---

## 📜 License
This project is open source and available under the [MIT License](LICENSE).
