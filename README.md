<div align="center">

# 3D UNet++ CBAM for Breast DCE-MRI Segmentation
### Automated 3D Breast Cancer Tumor Segmentation via Dense Nested Attention Networks

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC--BY--NC--40-green?style=for-the-badge)](https://creativecommons.org/licenses/by-nc/4.0/)

</div>

---

## 📌 Project Overview

This repository contains the official implementation of the **3D UNet++ with Convolutional Block Attention Modules (CBAM)** for automated 3D breast cancer tumor segmentation in Dynamic Contrast-Enhanced Magnetic Resonance Imaging (**DCE-MRI**). 

Developed by **Mihai-Alexandru Sîrbu** at the *National University of Science and Technology POLITEHNICA Bucharest* (Faculty of Automatic Control and Computers, Department of Automatic Control and Industrial Informatics).

Our proposed **3D UNet++ CBAM** model achieves a top-tier **Dice Similarity Coefficient (DSC) of 0.7380** and a **Normalized Hausdorff Distance (NormHD) of 0.1162** on the 306-patient multicenter test set, outperforming standard 3D U-Net baselines by **+5.1% DSC** and cutting boundary surface errors by over **50%**.

---

## 🖼️ System Pipeline & Model Architecture

### Overall System Architecture
The system accepts multi-phase NIfTI DCE-MRI volumes, performs isotropic 1.0mm³ spatial resampling and z-score normalization, and passes the temporal sequence into the 3D UNet++ CBAM network.

<div align="center">
  <img src="licenta/imagini%20licenta/schema%20bloc.png" alt="System Block Diagram" width="85%"/>
</div>

<br/>

### 3D UNet++ CBAM Network Architecture
The network integrates a 4-level 3D UNet++ dense nested skip connection backbone with 3D CBAM attention blocks attached at the output of every encoder level.

<div align="center">
  <img src="licenta/imagini%20licenta/arhitectura.png" alt="3D UNet++ CBAM Architecture" width="90%"/>
</div>

<br/>

### Key Innovations

1. **3D UNet++ Dense Nested Pathways**: Intermediate convolution nodes bridge encoder and decoder feature maps across scales, preserving fine geometric boundary details.
2. **3D CBAM Attention Modules**: Sequentially applied 3D Channel Attention (amplifying informative temporal contrast channels) and 3D Spatial Attention (focusing on subtle tumor voxels).
3. **Hard Negative Mining (v8)**: Incorporates 30% background-only patches (min distance $\ge 40$ voxels from tumor) during training to suppress background false positives.
4. **Hybrid Focal + Dice Loss**: Equal weighting of 3D Soft Dice Loss and Focal Loss ($0.5 \cdot L_{\text{Dice}} + 0.5 \cdot L_{\text{Focal}}$).

---

## 💻 Interactive 3D Web Application

The project includes an interactive web-based Flask application for real-time model inference and visual inspection of tumor segmentations.

### Interactive 3D Tumor Mesh Rendering
Visualizes 3D tumor geometry with voxel color coding (Green = True Positive, Red = False Negative, Blue = False Positive).

<div align="center">
  <img src="licenta/imagini%20licenta/imagini%20tumora%203d%20aplicatie%20live.png" alt="3D Tumor Web Visualization" width="85%"/>
</div>

---

## 📈 Experimental Results & Training Metrics

Evaluated on 306 multicenter test cases using **Dice Similarity Coefficient (DSC)** and **Normalized Hausdorff Distance (NormHD)**:

| Model / Architecture | Input Modality | DSC ↑ | NormHD ↓ |
| :--- | :---: | :---: | :---: |
| **Standard 3D U-Net Baseline** | Multiphase DCE-MRI | 0.6871 | 0.2455 |
| **Att-U-Node** *(Neural ODE + Attention)* | Multiphase DCE-MRI | 0.7027 | - |
| **Proposed 3D UNet++ CBAM (v8)** | **3-Phase DCE-MRI** | **0.7380** | **0.1162** |

### Cross-Validation Training Curves (v8)
Loss and Dice metric evolution across 3-fold cross-validation epochs:

<div align="center">
  <img src="licenta/imagini%20licenta/fold-uri%20v8.png" alt="Training Curves v8" width="85%"/>
</div>

---

## 📁 Repository Structure

```
.
├── README.md                           # Main project documentation
├── LICENSE                             # License (CC BY-NC 4.0)
│
└── licenta/                            # Core Model Implementation & Web Visualizer
    ├── train_v8.py                     # Main 3D UNet++ CBAM training pipeline with Hard Negative Mining
    ├── unetpp_mama_mia_v3.py           # UNet++ 3D model definition & LRU live patch loader
    ├── viewer_3d_tumori.py             # Interactive 3D/2D Plotly & WebGL tumor visualizer
    ├── live_demo_server.py             # Flask Web Server for real-time model inference & UI
    └── imagini licenta/                # Visual diagrams and web interface screenshots
```

---

## 🛠️ Quick Start & Installation

```bash
# Clone the repository
git clone https://github.com/sirbumihai/3d-medical-image-segmentation.git
cd 3d-medical-image-segmentation

# Create and activate environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy pandas SimpleITK nibabel matplotlib plotly flask scikit-learn
```

### Run Model Training (v8)
```bash
python licenta/train_v8.py
```

### Launch Interactive Web Server
```bash
python licenta/live_demo_server.py
```
Open `http://localhost:5000` in your web browser.

---

## 📄 License

This repository is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**.
