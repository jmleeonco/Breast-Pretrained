#!/usr/bin/env python3
"""
Model Inference Module

This module provides functionality to run inference on NIfTI images
using the breast segmentation model.

Author: AI Assistant
Date: 2025-09-16
"""

import torch
import numpy as np
import matplotlib.pyplot as plt


def run_model_inference(image_data, model_path='model/model.pt'):
    """
    Run model inference on NIfTI image data.
    
    Args:
        image_data: NIfTI image object containing data and metadata
        model_path: Path to the PyTorch model
        
    Returns:
        numpy.ndarray: Model predictions (C, H, W, D)
    """
    # Get image array from NIfTI object
    image_array = image_data.get_fdata()
    
    # Transpose image for model input: (H, W, D) -> (D, H, W)
    image_transposed = np.transpose(image_array, (2, 0, 1))
    
    # Get spacing and create tensor
    original_spacing = torch.Tensor(image_data.header.get_zooms())
    
    # Create input tensor
    input_tensor = torch.from_numpy(image_transposed).float()
    
    # Load model and run inference
    model_3d = torch.jit.load(model_path)
    model_3d.eval()
    
    with torch.no_grad():
        output = model_3d(input_tensor, original_spacing)
        output = output.cpu().detach().numpy()
    
    # Restore to original orientation: (C, D, H, W) -> (C, H, W, D)
    output_restored = np.transpose(output, (0, 2, 3, 1))
    
    return output_restored


def visualize_predictions(original_image, predictions, slice_idx=None, channel=1, overlay_alpha=0.3):
    """
    Visualize model predictions.
    
    Args:
        original_image: Original image (H, W, D)
        predictions: Model predictions (C, H, W, D)
        slice_idx: Slice index to visualize (default: middle slice)
        channel: Prediction channel to visualize (default: 1)
        overlay_alpha: Transparency for overlay (default: 0.3)
    """
    if slice_idx is None:
        slice_idx = original_image.shape[2] // 2
    
    plt.figure(figsize=(15, 5))
    
    # Original image
    plt.subplot(1, 3, 1)
    plt.imshow(original_image[:, :, slice_idx], cmap='gray')
    plt.title(f'Original Image (slice {slice_idx})')
    plt.axis('off')
    
    # Model prediction
    plt.subplot(1, 3, 2)
    plt.imshow(predictions[channel, :, :, slice_idx], cmap='jet')
    plt.title(f'Prediction (channel {channel})')
    plt.axis('off')
    
    # Overlay
    plt.subplot(1, 3, 3)
    plt.imshow(original_image[:, :, slice_idx], cmap='gray')
    plt.imshow(predictions[channel, :, :, slice_idx], cmap='jet', alpha=overlay_alpha)
    plt.title('Overlay')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()


def save_predictions(predictions, output_path, image_data, channel=1):
    """
    Save model predictions as NIfTI file.
    
    Args:
        predictions: Model predictions (C, H, W, D)
        output_path: Path to save the NIfTI file
        image_data: Original NIfTI image object for metadata
        channel: Which channel to save (default: 1)
    """
    import nibabel as nib
    
    # Create new NIfTI image with same affine and header
    prediction_nifti = nib.Nifti1Image(
        predictions[channel],
        image_data.affine,
        image_data.header
    )
    
    nib.save(prediction_nifti, output_path)


def get_prediction_stats(predictions):
    """
    Get statistics about the predictions.
    
    Args:
        predictions: Model predictions (C, H, W, D)
        
    Returns:
        dict: Dictionary containing prediction statistics
    """
    stats = {}
    
    for channel in range(predictions.shape[0]):
        channel_data = predictions[channel]
        stats[f'channel_{channel}'] = {
            'shape': channel_data.shape,
            'range': (np.min(channel_data), np.max(channel_data)),
            'mean': np.mean(channel_data),
            'std': np.std(channel_data),
            'non_zero_voxels': np.count_nonzero(channel_data > 0.5)
        }
    
    return stats


if __name__ == "__main__":
    # Example usage - requires converted NIfTI data
    pass
