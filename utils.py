#!/usr/bin/env python3
"""
DICOM to NIfTI Conversion Utilities

This module provides functionality to convert DICOM (.dcm) files to NIfTI format.
It can handle both single DICOM files and entire directories containing DICOM series.

Dependencies:
    pip install pydicom nibabel numpy SimpleITK

Author: AI Assistant
Date: 2025-09-16
"""

import os
import sys
import glob
import logging
from pathlib import Path
from typing import Union, List, Optional, Tuple
import warnings

try:
    import pydicom
    import nibabel as nib
    import numpy as np
    import SimpleITK as sitk
except ImportError as e:
    print(f"Missing required dependency: {e}")
    print("Please install required packages:")
    print("pip install pydicom nibabel numpy SimpleITK")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


class DICOMToNIfTIConverter:
    """
    A comprehensive DICOM to NIfTI converter class.
    
    This class provides methods to convert DICOM files to NIfTI format,
    handling both single files and entire series.
    """
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize the converter.
        
        Args:
            output_dir: Directory to save converted NIfTI files. 
                       If None, saves in same directory as input.
        """
        self.output_dir = output_dir
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
    
    def is_dicom_file(self, filepath: str) -> bool:
        """
        Check if a file is a valid DICOM file.
        
        Args:
            filepath: Path to the file to check
            
        Returns:
            bool: True if file is a valid DICOM file
        """
        try:
            pydicom.dcmread(filepath, stop_before_pixels=True)
            return True
        except Exception:
            return False
    
    def get_dicom_files(self, input_path: str) -> List[str]:
        """
        Get all DICOM files from a directory or return single file if it's a DICOM.
        
        Args:
            input_path: Path to directory or single DICOM file
            
        Returns:
            List[str]: List of DICOM file paths
        """
        if os.path.isfile(input_path):
            if self.is_dicom_file(input_path):
                return [input_path]
            else:
                raise ValueError(f"File {input_path} is not a valid DICOM file")
        
        elif os.path.isdir(input_path):
            dicom_files = []
            # Common DICOM extensions
            extensions = ['*.dcm', '*.DCM', '*.dicom', '*.DICOM', '*']
            
            for ext in extensions:
                pattern = os.path.join(input_path, ext)
                files = glob.glob(pattern)
                for file in files:
                    if self.is_dicom_file(file):
                        dicom_files.append(file)
            
            if not dicom_files:
                raise ValueError(f"No valid DICOM files found in {input_path}")
            
            return sorted(dicom_files)
        
        else:
            raise ValueError(f"Input path {input_path} does not exist")
    
    def get_series_info(self, dicom_files: List[str]) -> dict:
        """
        Extract series information from DICOM files.
        
        Args:
            dicom_files: List of DICOM file paths
            
        Returns:
            dict: Dictionary containing series information
        """
        series_dict = {}
        
        for file_path in dicom_files:
            try:
                ds = pydicom.dcmread(file_path, stop_before_pixels=True)
                
                # Get series identifier
                series_uid = getattr(ds, 'SeriesInstanceUID', 'Unknown')
                series_number = getattr(ds, 'SeriesNumber', 'Unknown')
                series_description = getattr(ds, 'SeriesDescription', 'Unknown')
                
                series_key = f"{series_number}_{series_uid}"
                
                if series_key not in series_dict:
                    series_dict[series_key] = {
                        'files': [],
                        'series_uid': series_uid,
                        'series_number': series_number,
                        'series_description': series_description,
                        'modality': getattr(ds, 'Modality', 'Unknown'),
                        'patient_id': getattr(ds, 'PatientID', 'Unknown')
                    }
                
                series_dict[series_key]['files'].append(file_path)
                
            except Exception as e:
                logger.warning(f"Could not read DICOM metadata from {file_path}: {e}")
        
        return series_dict
    
    def convert_series_to_nifti_sitk(self, dicom_files: List[str], output_path: str) -> bool:
        """
        Convert a DICOM series to NIfTI using SimpleITK (recommended method).
        
        Args:
            dicom_files: List of DICOM file paths in the series
            output_path: Path for output NIfTI file
            
        Returns:
            bool: True if conversion successful
        """
        try:
            # Read the DICOM series
            reader = sitk.ImageSeriesReader()
            reader.SetFileNames(dicom_files)
            
            # Read the image
            image = reader.Execute()
            
            # Write as NIfTI
            sitk.WriteImage(image, output_path)
            
            logger.info(f"Successfully converted {len(dicom_files)} DICOM files to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"SimpleITK conversion failed: {e}")
            return False
    
    def convert_series_to_nifti_manual(self, dicom_files: List[str], output_path: str) -> bool:
        """
        Convert a DICOM series to NIfTI using manual method (fallback).
        
        Args:
            dicom_files: List of DICOM file paths in the series
            output_path: Path for output NIfTI file
            
        Returns:
            bool: True if conversion successful
        """
        try:
            # Read all DICOM files
            dicom_data = []
            positions = []
            
            for file_path in dicom_files:
                ds = pydicom.dcmread(file_path)
                dicom_data.append(ds)
                
                # Get slice position for sorting
                if hasattr(ds, 'ImagePositionPatient'):
                    positions.append(float(ds.ImagePositionPatient[2]))  # Z-coordinate
                elif hasattr(ds, 'SliceLocation'):
                    positions.append(float(ds.SliceLocation))
                else:
                    positions.append(0)
            
            # Sort by position
            sorted_indices = np.argsort(positions)
            dicom_data = [dicom_data[i] for i in sorted_indices]
            
            # Extract pixel data
            pixel_arrays = []
            for ds in dicom_data:
                pixel_array = ds.pixel_array
                
                # Apply rescale slope and intercept if available
                if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                    pixel_array = pixel_array * ds.RescaleSlope + ds.RescaleIntercept
                
                pixel_arrays.append(pixel_array)
            
            # Stack into 3D volume
            volume = np.stack(pixel_arrays, axis=-1)
            
            # Get voxel spacing
            ds = dicom_data[0]
            pixel_spacing = getattr(ds, 'PixelSpacing', [1.0, 1.0])
            slice_thickness = getattr(ds, 'SliceThickness', 1.0)
            
            # Create affine matrix (simplified)
            affine = np.eye(4)
            affine[0, 0] = pixel_spacing[0]
            affine[1, 1] = pixel_spacing[1]
            affine[2, 2] = slice_thickness
            
            # Create NIfTI image
            nifti_img = nib.Nifti1Image(volume, affine)
            
            # Save
            nib.save(nifti_img, output_path)
            
            logger.info(f"Successfully converted {len(dicom_files)} DICOM files to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Manual conversion failed: {e}")
            return False
    
    def convert_to_nifti(self, input_path: str, output_filename: Optional[str] = None, 
                        method: str = 'sitk') -> Union[str, List[str]]:
        """
        Convert DICOM files to NIfTI format.
        
        Args:
            input_path: Path to DICOM file or directory containing DICOM files
            output_filename: Custom output filename (optional)
            method: Conversion method ('sitk' for SimpleITK, 'manual' for manual conversion)
            
        Returns:
            Union[str, List[str]]: Path(s) to converted NIfTI file(s)
        """
        # Get DICOM files
        dicom_files = self.get_dicom_files(input_path)
        logger.info(f"Found {len(dicom_files)} DICOM files")
        
        # Group by series
        series_dict = self.get_series_info(dicom_files)
        logger.info(f"Found {len(series_dict)} DICOM series")
        
        output_paths = []
        
        for series_key, series_info in series_dict.items():
            # Generate output filename
            if output_filename and len(series_dict) == 1:
                # Single series with custom filename
                output_name = output_filename
            else:
                # Multiple series or no custom filename
                patient_id = series_info['patient_id'].replace(' ', '_')
                series_num = series_info['series_number']
                series_desc = series_info['series_description'].replace(' ', '_')
                modality = series_info['modality']
                
                output_name = f"{patient_id}_{modality}_Series{series_num}_{series_desc}.nii.gz"
            
            # Determine output directory
            if self.output_dir:
                output_path = os.path.join(self.output_dir, output_name)
            else:
                if os.path.isdir(input_path):
                    output_path = os.path.join(input_path, output_name)
                else:
                    output_path = os.path.join(os.path.dirname(input_path), output_name)
            
            # Convert series
            success = False
            if method.lower() == 'sitk':
                success = self.convert_series_to_nifti_sitk(series_info['files'], output_path)
            elif method.lower() == 'manual':
                success = self.convert_series_to_nifti_manual(series_info['files'], output_path)
            else:
                raise ValueError(f"Unknown method: {method}. Use 'sitk' or 'manual'")
            
            # Try fallback method if primary method fails
            if not success:
                logger.warning(f"Primary method failed, trying fallback...")
                if method.lower() == 'sitk':
                    success = self.convert_series_to_nifti_manual(series_info['files'], output_path)
                else:
                    success = self.convert_series_to_nifti_sitk(series_info['files'], output_path)
            
            if success:
                output_paths.append(output_path)
                logger.info(f"Series {series_key}: {len(series_info['files'])} files -> {output_path}")
            else:
                logger.error(f"Failed to convert series {series_key}")
        
        return output_paths[0] if len(output_paths) == 1 else output_paths


def convert_dicom_to_nifti(input_path: str, output_dir: Optional[str] = None, 
                          output_filename: Optional[str] = None, method: str = 'sitk') -> Union[str, List[str]]:
    """
    Convenience function to convert DICOM files to NIfTI format.
    
    Args:
        input_path: Path to DICOM file or directory containing DICOM files
        output_dir: Directory to save converted files (optional)
        output_filename: Custom output filename (optional, only for single series)
        method: Conversion method ('sitk' for SimpleITK, 'manual' for manual conversion)
        
    Returns:
        Union[str, List[str]]: Path(s) to converted NIfTI file(s)
    """
    converter = DICOMToNIfTIConverter(output_dir)
    return converter.convert_to_nifti(input_path, output_filename, method)


def load_dicom_as_nifti(input_path: str, method: str = 'manual'):
    """
    Load DICOM files and return as NIfTI image object without saving to disk.
    Uses manual method for better control over slice ordering.
    
    Args:
        input_path: Path to DICOM file or directory containing DICOM files
        method: Conversion method ('manual' recommended for proper slice ordering)
        
    Returns:
        nibabel.Nifti1Image: NIfTI image object
    """
    converter = DICOMToNIfTIConverter()
    
    # Get DICOM files
    dicom_files = converter.get_dicom_files(input_path)
    logger.info(f"Found {len(dicom_files)} DICOM files")
    
    # Read DICOM files and extract metadata
    dicom_data = []
    for file_path in dicom_files:
        try:
            ds = pydicom.dcmread(file_path)
            
            # Get slice position for sorting
            if hasattr(ds, 'ImagePositionPatient'):
                pos_z = float(ds.ImagePositionPatient[2])
            elif hasattr(ds, 'SliceLocation'):
                pos_z = float(ds.SliceLocation)
            else:
                pos_z = float(getattr(ds, 'InstanceNumber', 0))
            
            dicom_data.append((ds, pos_z, file_path))
        except Exception as e:
            logger.warning(f"Could not read DICOM file {file_path}: {e}")
    
    if not dicom_data:
        raise ValueError("No valid DICOM files found")
    
    # Sort by position
    dicom_data.sort(key=lambda x: x[1])
    logger.info(f"Sorted {len(dicom_data)} DICOM slices by position")
    
    # Extract pixel data
    pixel_arrays = []
    first_ds = dicom_data[0][0]
    
    for ds, pos_z, file_path in dicom_data:
        try:
            pixel_array = ds.pixel_array.astype(np.float32)
            
            # Apply rescale slope and intercept if available
            if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                pixel_array = pixel_array * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
            
            pixel_arrays.append(pixel_array)
        except Exception as e:
            logger.warning(f"Could not read pixel data from {file_path}: {e}")
    
    if not pixel_arrays:
        raise ValueError("No pixel data could be extracted")
    
    # Stack into 3D volume
    volume = np.stack(pixel_arrays, axis=2)  # (height, width, depth)
    logger.info(f"Created 3D volume with shape: {volume.shape}")
    
    # Get voxel spacing
    pixel_spacing = getattr(first_ds, 'PixelSpacing', [1.0, 1.0])
    slice_thickness = getattr(first_ds, 'SliceThickness', 3.0)  # Default 3mm for CT
    
    # Calculate actual slice thickness from positions if available
    if len(dicom_data) > 1:
        pos_diffs = [dicom_data[i+1][1] - dicom_data[i][1] for i in range(len(dicom_data)-1)]
        if pos_diffs:
            actual_thickness = abs(np.median(pos_diffs))
            if actual_thickness > 0:
                slice_thickness = actual_thickness
    
    logger.info(f"Voxel spacing: {pixel_spacing[0]:.3f} x {pixel_spacing[1]:.3f} x {slice_thickness:.3f} mm")
    
    # Create affine matrix
    affine = np.eye(4)
    affine[0, 0] = float(pixel_spacing[0])
    affine[1, 1] = float(pixel_spacing[1])
    affine[2, 2] = float(slice_thickness)
    
    # Set origin if available
    if hasattr(first_ds, 'ImagePositionPatient'):
        affine[0, 3] = float(first_ds.ImagePositionPatient[0])
        affine[1, 3] = float(first_ds.ImagePositionPatient[1])
        affine[2, 3] = float(first_ds.ImagePositionPatient[2])
    
    # Create NIfTI image
    nifti_img = nib.Nifti1Image(volume, affine)
    
    logger.info(f"Created NIfTI image: {nifti_img.shape}")
    return nifti_img


def get_dicom_info(input_path: str) -> dict:
    """
    Get information about DICOM files without converting them.
    
    Args:
        input_path: Path to DICOM file or directory
        
    Returns:
        dict: Dictionary containing DICOM series information
    """
    converter = DICOMToNIfTIConverter()
    dicom_files = converter.get_dicom_files(input_path)
    return converter.get_series_info(dicom_files)


def convert_dicom_to_nifti(dicom_path: str) -> 'nibabel.Nifti1Image':
    """
    Convert DICOM files to NIfTI format.
    
    Args:
        dicom_path: Path to DICOM directory or file
        
    Returns:
        nibabel.Nifti1Image: NIfTI image object containing data and metadata
    """
    # Load DICOM directly as NIfTI image (no file saved)
    image_data = load_dicom_as_nifti(dicom_path)
    
    return image_data


def save_nifti(image_array, output_path: str, reference_image_data=None):
    """
    Save numpy array as NIfTI file.
    
    Args:
        image_array: Image data as numpy array
        output_path: Path to save the NIfTI file
        reference_image_data: Reference NIfTI image for metadata (optional)
    """
    import nibabel as nib
    
    if reference_image_data is not None:
        # Use reference image's affine and header
        nifti_img = nib.Nifti1Image(
            image_array,
            reference_image_data.affine,
            reference_image_data.header
        )
    else:
        # Create with identity affine
        affine = np.eye(4)
        nifti_img = nib.Nifti1Image(image_array, affine)
    
    nib.save(nifti_img, output_path)


def get_image_info(image_data) -> dict:
    """
    Get information about the NIfTI image.
    
    Args:
        image_data: NIfTI image object
        
    Returns:
        dict: Dictionary containing image information
    """
    image_array = image_data.get_fdata()
    
    return {
        'shape': image_array.shape,
        'spacing': image_data.header.get_zooms(),
        'data_range': (np.min(image_array), np.max(image_array)),
        'data_type': image_array.dtype,
        'affine': image_data.affine
    }


def visualize_predictions(image_data, predictions, slice_idx=140, overlay_scale=1000, figsize=(15, 10), 
                         class_names=None):
    """
    Visualize model predictions alongside original image for all classes.
    
    Args:
        image_data: NIfTI image object or numpy array (H, W, D)
        predictions: Model predictions (C, H, W, D)
        slice_idx: Slice index to visualize (default: 140)
        overlay_scale: Scale factor for overlay visualization (default: 1000)
        figsize: Figure size tuple (default: (15, 10))
        class_names: List of class names (default: ['background', 'Breast_R', 'Breast_L'])
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Get image array
    if hasattr(image_data, 'get_fdata'):
        image = image_data.get_fdata()
    else:
        image = image_data
    
    num_classes = predictions.shape[0]
    
    # Set default class names if not provided
    if class_names is None:
        class_names = ['background', 'Breast_R', 'Breast_L']
    
    # Ensure we have enough class names
    while len(class_names) < num_classes:
        class_names.append(f'Class_{len(class_names)}')
    
    # Create subplot layout: 2 rows, with original + overlay in top row, all classes in bottom row
    fig, axes = plt.subplots(2, max(3, num_classes), figsize=figsize)
    
    # Top row: Original, Combined overlay, and empty space
    # Min-max normalize the image for better contrast
    image_slice = image[:, :, slice_idx]
    image_normalized = (image_slice - np.min(image_slice)) / (np.max(image_slice) - np.min(image_slice))
    
    # Original image
    axes[0, 0].imshow(image_normalized, cmap='gray')
    axes[0, 0].set_title(f'Original (slice {slice_idx})')
    axes[0, 0].axis('off')
    
    # Combined contour overlay
    axes[0, 1].imshow(image_normalized, cmap='gray')
    
    # Define colors for each class
    class_colors = ['red', 'green', 'blue', 'yellow', 'magenta', 'cyan']
    
    for class_idx in range(num_classes):
        pred_mask = predictions[class_idx, :, :, slice_idx]
        
        # Check if there are any predictions for this class
        if np.max(pred_mask) > 0:
            # Get color for this class
            if class_idx < len(class_colors):
                color = class_colors[class_idx]
            else:
                # Use a cycling pattern for additional classes
                color = class_colors[class_idx % len(class_colors)]
            
            # Use more permissive thresholding - show top 50% of predictions
            threshold = np.percentile(pred_mask, 50)
            
            # Create multiple contour levels based on the data range
            max_val = np.max(pred_mask)
            min_val = threshold
            
            if max_val > min_val:
                # Create 3-5 contour levels between threshold and max
                contour_levels = np.linspace(min_val, max_val, 4)[1:]  # Skip the first (lowest) level
                
                try:
                    contours = axes[0, 1].contour(pred_mask, levels=contour_levels, 
                                                colors=[color], linewidths=2.0, alpha=0.9)
                    # Add labels for the contours
                    axes[0, 1].clabel(contours, inline=True, fontsize=8, fmt=class_names[class_idx][:8])
                    print(f"Drew contours for {class_names[class_idx]} with {len(contour_levels)} levels, max val: {max_val:.4f}")
                except Exception as e:
                    print(f"Failed to draw contours for class {class_idx}: {e}")
                    # Fallback: draw a simple contour at 50% of max value
                    try:
                        simple_level = max_val * 0.5
                        contours = axes[0, 1].contour(pred_mask, levels=[simple_level], 
                                                    colors=[color], linewidths=2.0, alpha=0.9)
                        axes[0, 1].clabel(contours, inline=True, fontsize=8, fmt=class_names[class_idx][:8])
                    except:
                        print(f"Even simple contour failed for class {class_idx}")
            else:
                print(f"No valid contour levels for class {class_idx}: max={max_val:.4f}, threshold={min_val:.4f}")
        else:
            print(f"No predictions found for {class_names[class_idx]}")
    
    axes[0, 1].set_title('Contour Overlay')
    axes[0, 1].axis('off')
    
    # Hide remaining top row subplots
    for i in range(2, axes.shape[1]):
        axes[0, i].axis('off')
    
    # Bottom row: Individual class predictions
    for class_idx in range(num_classes):
        col_idx = class_idx
        if col_idx < axes.shape[1]:
            pred_slice = predictions[class_idx, :, :, slice_idx]
            im = axes[1, col_idx].imshow(pred_slice, cmap='hot')
            axes[1, col_idx].set_title(class_names[class_idx])
            axes[1, col_idx].axis('off')
            
            # Add colorbar for each prediction
            plt.colorbar(im, ax=axes[1, col_idx], fraction=0.046, pad=0.04)
    
    # Hide remaining bottom row subplots
    for i in range(num_classes, axes.shape[1]):
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()


# Command-line interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert DICOM files to NIfTI format")
    parser.add_argument("input_path", help="Path to DICOM file or directory")
    parser.add_argument("-o", "--output", help="Output directory")
    parser.add_argument("-n", "--name", help="Output filename (for single series only)")
    parser.add_argument("-m", "--method", choices=['sitk', 'manual'], default='sitk',
                       help="Conversion method (default: sitk)")
    parser.add_argument("-i", "--info", action='store_true',
                       help="Show DICOM information without converting")
    parser.add_argument("-v", "--verbose", action='store_true',
                       help="Verbose output")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        if args.info:
            # Just show information
            info = get_dicom_info(args.input_path)
            print("\nDICOM Series Information:")
            print("=" * 50)
            for series_key, series_info in info.items():
                print(f"Series: {series_key}")
                print(f"  Description: {series_info['series_description']}")
                print(f"  Modality: {series_info['modality']}")
                print(f"  Patient ID: {series_info['patient_id']}")
                print(f"  Number of files: {len(series_info['files'])}")
                print()
        else:
            # Convert files
            output_paths = convert_dicom_to_nifti(
                args.input_path, 
                args.output, 
                args.name, 
                args.method
            )
            
            print("\nConversion completed successfully!")
            print("Output files:")
            if isinstance(output_paths, list):
                for path in output_paths:
                    print(f"  - {path}")
            else:
                print(f"  - {output_paths}")
                
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)
