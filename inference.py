#!/usr/bin/env python3
"""
DICOM Inference Module

This module provides a complete pipeline for running inference on DICOM files
using the breast segmentation model.

Author: AI Assistant
Date: 2025-09-16
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from utils import load_dicom_as_nifti


def run_inference(dicom_path, model_path='model/model.pt'):
    """
    Run inference on DICOM files.
    
    Args:
        dicom_path: Path to DICOM directory or file
        model_path: Path to the PyTorch model
        
    Returns:
        tuple: (original_image, model_output, image_data)
            - original_image: Original CT image as numpy array (H, W, D)
            - model_output: Model predictions as numpy array (C, H, W, D)  
            - image_data: NIfTI image object for metadata access
    """
    print("Loading DICOM files...")
    
    # Load DICOM directly as NIfTI image (no file saved)
    image_data = load_dicom_as_nifti(dicom_path)
    
    # Get image data and transpose for model input
    image = image_data.get_fdata()
    image_transposed = np.transpose(image, (2, 0, 1))  # (D, H, W)
    
    print(f'Original image shape: {image.shape}')
    print(f'Transposed for model: {image_transposed.shape}')
    
    # Get spacing and create tensor
    original_spacing = torch.Tensor(image_data.header.get_zooms())
    print(f'Voxel spacing: {original_spacing}')
    
    # Create input tensor
    input_tensor = torch.from_numpy(image_transposed).float()
    
    # Load model and run inference
    print("Loading model and running inference...")
    model_3d = torch.jit.load(model_path)
    model_3d.eval()
    
    with torch.no_grad():
        output = model_3d(input_tensor, original_spacing)
        output = output.cpu().detach().numpy()
    
    print(f"Model output shape: {output.shape}")
    
    # Restore to original orientation
    # Model output: (channels, depth, height, width) = (C, D, H, W)
    # We want: (channels, height, width, depth) = (C, H, W, D)
    output_restored = np.transpose(output, (0, 2, 3, 1))
    print(f'Output restored shape: {output_restored.shape}')
    
    print("Inference complete!")
    return image, output_restored, image_data


def visualize_results(original_image, model_output, slice_idx=None, channel=1, overlay_alpha=0.3):
    """
    Visualize inference results.
    
    Args:
        original_image: Original CT image (H, W, D)
        model_output: Model predictions (C, H, W, D)
        slice_idx: Slice index to visualize (default: middle slice)
        channel: Model output channel to visualize (default: 1)
        overlay_alpha: Transparency for overlay (default: 0.3)
    """
    if slice_idx is None:
        slice_idx = original_image.shape[2] // 2
    
    plt.figure(figsize=(15, 5))
    
    # Original image
    plt.subplot(1, 3, 1)
    plt.imshow(original_image[:, :, slice_idx], cmap='gray')
    plt.title(f'Original CT (slice {slice_idx})')
    plt.axis('off')
    
    # Model prediction
    plt.subplot(1, 3, 2)
    plt.imshow(model_output[channel, :, :, slice_idx], cmap='jet')
    plt.title(f'Prediction (channel {channel})')
    plt.axis('off')
    
    # Overlay
    plt.subplot(1, 3, 3)
    plt.imshow(original_image[:, :, slice_idx], cmap='gray')
    plt.imshow(model_output[channel, :, :, slice_idx], cmap='jet', alpha=overlay_alpha)
    plt.title('Overlay')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()


def save_results(model_output, output_path, image_data):
    """
    Save model predictions as NIfTI file.
    
    Args:
        model_output: Model predictions (C, H, W, D)
        output_path: Path to save the NIfTI file
        image_data: Original NIfTI image object for metadata
    """
    import nibabel as nib
    
    # Create new NIfTI image with same affine and header
    output_nifti = nib.Nifti1Image(
        model_output[1],  # Save channel 1 as example
        image_data.affine,
        image_data.header
    )
    
    nib.save(output_nifti, output_path)
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    # Example usage
    dicom_path = "data/CT"
    
    # Run inference
    original_image, predictions, image_data = run_inference(dicom_path)
    
    # Visualize results
    visualize_results(original_image, predictions, slice_idx=140)
    
    # Save results (optional)
    # save_results(predictions, "predictions.nii.gz", image_data)
