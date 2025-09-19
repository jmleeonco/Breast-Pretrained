# Breast Segmentation Model

A deep learning model for automated breast segmentation from CT scans. This project provides tools to convert DICOM files to NIfTI format and run inference using a pre-trained PyTorch model for breast tissue segmentation.

## 🎯 Overview

This project implements a complete pipeline for:
- **DICOM to NIfTI conversion** with proper metadata handling
- **3D breast segmentation** using a pre-trained deep learning model
- **Multi-class prediction** for background, right breast, and left breast

## 📋 Features

- ✅ **DICOM Support**: Automatic conversion from DICOM files to NIfTI format
- ✅ **Robust Processing**: Handles slice ordering, spacing, and Hounsfield Unit conversion
- ✅ **3D Model Inference**: PyTorch JIT-compiled model for efficient inference
- ✅ **Multi-class Segmentation**: Background, Right Breast, Left Breast classification
- ✅ **Jupyter Integration**: Ready-to-use notebook for interactive analysis
- ✅ **Modular Design**: Separate utilities for conversion and inference

## 🛠️ Installation

### Prerequisites

```bash
pip install torch torchvision
pip install nibabel pydicom SimpleITK
pip install matplotlib numpy
pip install jupyter
```

### Clone Repository

```bash
git clone <repository-url>
cd Breast-Pretrained
```

## 📁 Project Structure

```
Breast-Pretrained/
├── README.md                 # This file
├── utils.py                  # DICOM conversion utilities
├── model_inference.py        # Model inference functions
├── inference.py              # Complete DICOM-to-prediction pipeline
├── test.ipynb               # Interactive Jupyter notebook
├── model/
│   └── model.pt             # Pre-trained PyTorch model
└── data/
    └── CT/                  # Sample DICOM files
```

## 🚀 Quick Start

### 1. Interactive Notebook (Recommended)

Open and run the Jupyter notebook:

```bash
jupyter notebook test.ipynb
```

The notebook contains two cells:
- **Cell 1**: DICOM conversion and model inference
- **Cell 2**: Results analysis

### 2. Python Script Usage

#### Basic DICOM to NIfTI Conversion

```python
from utils import convert_dicom_to_nifti

# Convert DICOM files to NIfTI format
image_data = convert_dicom_to_nifti("path/to/dicom/folder")

# Get image information
from utils import get_image_info
info = get_image_info(image_data)
print(f"Image shape: {info['shape']}")
print(f"Voxel spacing: {info['spacing']}")
```

#### Model Inference

```python
from model_inference import run_model_inference

# Run inference on NIfTI image
predictions = run_model_inference(image_data)
```

## 📈 Output Analysis

### Prediction Format
- **Shape**: (C, H, W, D) where C=3 classes, H×W×D is the image dimensions
- **Values**: Continuous probability values (0.0 to 1.0)
- **Classes**: 0=Background, 1=Right Breast, 2=Left Breast

## 📝 File Formats

### Supported Input Formats
- **DICOM**: `.dcm` files in directories
- **NIfTI**: `.nii`, `.nii.gz` files

### Output Formats
- **NIfTI**: Segmentation masks
- **NumPy**: Raw prediction arrays

---

**Happy Segmenting! 🎯**
