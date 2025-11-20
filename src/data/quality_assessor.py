"""
Image Quality Assessment Module

This module provides functionality to assess the quality of facial emotion images
based on multiple metrics including brightness, blur, face detection confidence,
and resolution.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from facenet_pytorch import MTCNN
import torch


@dataclass
class QualityMetrics:
    """Data class to store quality metrics for an image"""
    image_path: str
    brightness: float  # Mean pixel value (0-255)
    blur_score: float  # Laplacian variance
    face_confidence: float  # MTCNN confidence (0-1)
    resolution: Tuple[int, int]  # (width, height)
    is_too_dark: bool
    is_too_bright: bool
    is_blurry: bool
    is_low_resolution: bool
    overall_quality: str  # 'good', 'acceptable', 'poor'


class ImageQualityAssessor:
    """
    Assess image quality based on multiple metrics:
    - Brightness check
    - Blur detection
    - Face detection quality
    - Resolution check
    """
    
    def __init__(
        self,
        brightness_range: Tuple[int, int] = (30, 225),
        blur_threshold: float = 100.0,
        face_confidence_threshold: float = 0.9,
        min_resolution: Tuple[int, int] = (48, 48),
        device: str = None
    ):
        """
        Initialize the ImageQualityAssessor
        
        Args:
            brightness_range: (min, max) acceptable brightness values
            blur_threshold: Minimum Laplacian variance for sharp images
            face_confidence_threshold: Minimum MTCNN confidence score
            min_resolution: Minimum (width, height) in pixels
            device: Device for MTCNN ('cuda' or 'cpu'). Auto-detect if None.
        """
        self.brightness_min, self.brightness_max = brightness_range
        self.blur_threshold = blur_threshold
        self.face_confidence_threshold = face_confidence_threshold
        self.min_resolution = min_resolution
        
        # Auto-detect device if not specified
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        # Initialize MTCNN for face detection
        self.mtcnn = MTCNN(
            keep_all=False,
            device=self.device,
            post_process=False
        )
    
    def _check_brightness(self, image: np.ndarray) -> Tuple[float, bool, bool]:
        """
        Check image brightness
        
        Args:
            image: Input image (BGR or grayscale)
            
        Returns:
            Tuple of (brightness_value, is_too_dark, is_too_bright)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        mean_brightness = float(np.mean(gray))
        is_too_dark = mean_brightness < self.brightness_min
        is_too_bright = mean_brightness > self.brightness_max
        
        return mean_brightness, is_too_dark, is_too_bright
    
    def _detect_blur(self, image: np.ndarray) -> Tuple[float, bool]:
        """
        Detect blur using Laplacian variance
        
        Args:
            image: Input image (BGR or grayscale)
            
        Returns:
            Tuple of (blur_score, is_blurry)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = float(laplacian.var())
        is_blurry = blur_score < self.blur_threshold
        
        return blur_score, is_blurry
    
    def _check_face_quality(self, image: np.ndarray) -> float:
        """
        Check face detection quality using MTCNN
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Face detection confidence (0-1), or 0.0 if no face detected
        """
        try:
            # Convert BGR to RGB for MTCNN
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect face
            boxes, probs = self.mtcnn.detect(rgb_image)
            
            if boxes is not None and len(boxes) > 0:
                # Return highest confidence if multiple faces
                return float(probs[0])
            else:
                return 0.0
                
        except Exception as e:
            print(f"Warning: Face detection failed - {str(e)}")
            return 0.0
    
    def _check_resolution(self, image: np.ndarray) -> Tuple[Tuple[int, int], bool]:
        """
        Check image resolution
        
        Args:
            image: Input image
            
        Returns:
            Tuple of ((width, height), is_low_resolution)
        """
        height, width = image.shape[:2]
        resolution = (width, height)
        is_low_resolution = (
            width < self.min_resolution[0] or 
            height < self.min_resolution[1]
        )
        
        return resolution, is_low_resolution
    
    def _determine_overall_quality(
        self,
        is_too_dark: bool,
        is_too_bright: bool,
        is_blurry: bool,
        is_low_resolution: bool,
        face_confidence: float
    ) -> str:
        """
        Determine overall quality based on individual metrics
        
        Returns:
            'good', 'acceptable', or 'poor'
        """
        # Count quality issues
        issues = sum([
            is_too_dark,
            is_too_bright,
            is_blurry,
            is_low_resolution,
            face_confidence < self.face_confidence_threshold
        ])
        
        if issues == 0:
            return 'good'
        elif issues <= 2:
            return 'acceptable'
        else:
            return 'poor'
    
    def assess_image(self, image_path: str) -> QualityMetrics:
        """
        Assess quality of a single image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            QualityMetrics object with all quality scores and flags
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")
            
            # Check brightness
            brightness, is_too_dark, is_too_bright = self._check_brightness(image)
            
            # Detect blur
            blur_score, is_blurry = self._detect_blur(image)
            
            # Check face quality
            face_confidence = self._check_face_quality(image)
            
            # Check resolution
            resolution, is_low_resolution = self._check_resolution(image)
            
            # Determine overall quality
            overall_quality = self._determine_overall_quality(
                is_too_dark,
                is_too_bright,
                is_blurry,
                is_low_resolution,
                face_confidence
            )
            
            return QualityMetrics(
                image_path=image_path,
                brightness=brightness,
                blur_score=blur_score,
                face_confidence=face_confidence,
                resolution=resolution,
                is_too_dark=is_too_dark,
                is_too_bright=is_too_bright,
                is_blurry=is_blurry,
                is_low_resolution=is_low_resolution,
                overall_quality=overall_quality
            )
            
        except Exception as e:
            print(f"Error assessing {image_path}: {str(e)}")
            # Return metrics with zero values to indicate failure
            return QualityMetrics(
                image_path=image_path,
                brightness=0.0,
                blur_score=0.0,
                face_confidence=0.0,
                resolution=(0, 0),
                is_too_dark=True,
                is_too_bright=False,
                is_blurry=True,
                is_low_resolution=True,
                overall_quality='poor'
            )

    def assess_batch(
        self,
        image_paths: List[str],
        n_workers: int = None,
        save_csv: Optional[str] = None
    ) -> List[QualityMetrics]:
        """
        Assess quality of multiple images with multiprocessing
        
        Args:
            image_paths: List of image file paths
            n_workers: Number of worker processes (default: 4-8 based on CPU count)
            save_csv: Optional path to save results as CSV
            
        Returns:
            List of QualityMetrics objects
        """
        # Determine number of workers
        if n_workers is None:
            n_workers = min(8, max(4, cpu_count() - 1))
        
        print(f"Assessing {len(image_paths)} images using {n_workers} workers...")
        
        # Process images with multiprocessing and progress bar
        results = []
        
        # Use multiprocessing pool
        with Pool(processes=n_workers) as pool:
            # Use imap for progress tracking
            for metrics in tqdm(
                pool.imap(self._assess_image_wrapper, image_paths),
                total=len(image_paths),
                desc="Quality Assessment",
                unit="image"
            ):
                results.append(metrics)
        
        # Save to CSV if requested
        if save_csv:
            self._save_metrics_to_csv(results, save_csv)
            print(f"Quality metrics saved to: {save_csv}")
        
        return results
    
    def _assess_image_wrapper(self, image_path: str) -> QualityMetrics:
        """
        Wrapper for assess_image to handle exceptions gracefully in multiprocessing
        
        Args:
            image_path: Path to image file
            
        Returns:
            QualityMetrics object
        """
        try:
            return self.assess_image(image_path)
        except Exception as e:
            # Log error and skip corrupted image
            print(f"Skipping corrupted image {image_path}: {str(e)}")
            return QualityMetrics(
                image_path=image_path,
                brightness=0.0,
                blur_score=0.0,
                face_confidence=0.0,
                resolution=(0, 0),
                is_too_dark=True,
                is_too_bright=False,
                is_blurry=True,
                is_low_resolution=True,
                overall_quality='poor'
            )
    
    def _save_metrics_to_csv(
        self,
        metrics_list: List[QualityMetrics],
        output_path: str
    ) -> None:
        """
        Save quality metrics to CSV file
        
        Args:
            metrics_list: List of QualityMetrics objects
            output_path: Path to save CSV file
        """
        # Convert metrics to DataFrame
        data = []
        for metrics in metrics_list:
            data.append({
                'image_path': metrics.image_path,
                'brightness': metrics.brightness,
                'blur_score': metrics.blur_score,
                'face_confidence': metrics.face_confidence,
                'width': metrics.resolution[0],
                'height': metrics.resolution[1],
                'is_too_dark': metrics.is_too_dark,
                'is_too_bright': metrics.is_too_bright,
                'is_blurry': metrics.is_blurry,
                'is_low_resolution': metrics.is_low_resolution,
                'overall_quality': metrics.overall_quality
            })
        
        df = pd.DataFrame(data)
        
        # Create output directory if it doesn't exist
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save to CSV
        df.to_csv(output_path, index=False)
    
    def filter_low_quality(
        self,
        metrics_list: List[QualityMetrics],
        remove_poor: bool = True,
        remove_acceptable: bool = False
    ) -> List[str]:
        """
        Filter out low quality images based on quality metrics
        
        Args:
            metrics_list: List of QualityMetrics objects
            remove_poor: Remove images with 'poor' quality
            remove_acceptable: Remove images with 'acceptable' quality
            
        Returns:
            List of image paths that pass quality filters
        """
        filtered_paths = []
        
        for metrics in metrics_list:
            # Skip poor quality images if requested
            if remove_poor and metrics.overall_quality == 'poor':
                continue
            
            # Skip acceptable quality images if requested
            if remove_acceptable and metrics.overall_quality == 'acceptable':
                continue
            
            filtered_paths.append(metrics.image_path)
        
        return filtered_paths
    
    def generate_quality_report(
        self,
        metrics_list: List[QualityMetrics]
    ) -> dict:
        """
        Generate a summary report of quality assessment results
        
        Args:
            metrics_list: List of QualityMetrics objects
            
        Returns:
            Dictionary with quality statistics
        """
        total_images = len(metrics_list)
        
        if total_images == 0:
            return {
                'total_images': 0,
                'quality_distribution': {},
                'issue_counts': {},
                'average_metrics': {}
            }
        
        # Count quality distribution
        quality_counts = {'good': 0, 'acceptable': 0, 'poor': 0}
        for metrics in metrics_list:
            quality_counts[metrics.overall_quality] += 1
        
        # Count specific issues
        issue_counts = {
            'too_dark': sum(m.is_too_dark for m in metrics_list),
            'too_bright': sum(m.is_too_bright for m in metrics_list),
            'blurry': sum(m.is_blurry for m in metrics_list),
            'low_resolution': sum(m.is_low_resolution for m in metrics_list),
            'low_face_confidence': sum(
                m.face_confidence < self.face_confidence_threshold 
                for m in metrics_list
            )
        }
        
        # Calculate average metrics
        avg_brightness = np.mean([m.brightness for m in metrics_list])
        avg_blur_score = np.mean([m.blur_score for m in metrics_list])
        avg_face_confidence = np.mean([m.face_confidence for m in metrics_list])
        
        report = {
            'total_images': total_images,
            'quality_distribution': {
                'good': quality_counts['good'],
                'good_percentage': (quality_counts['good'] / total_images) * 100,
                'acceptable': quality_counts['acceptable'],
                'acceptable_percentage': (quality_counts['acceptable'] / total_images) * 100,
                'poor': quality_counts['poor'],
                'poor_percentage': (quality_counts['poor'] / total_images) * 100
            },
            'issue_counts': issue_counts,
            'issue_percentages': {
                k: (v / total_images) * 100 
                for k, v in issue_counts.items()
            },
            'average_metrics': {
                'brightness': float(avg_brightness),
                'blur_score': float(avg_blur_score),
                'face_confidence': float(avg_face_confidence)
            }
        }
        
        return report


def assess_dataset_quality(
    image_paths: List[str],
    output_csv: str,
    n_workers: int = None,
    brightness_range: Tuple[int, int] = (30, 225),
    blur_threshold: float = 100.0,
    face_confidence_threshold: float = 0.9,
    min_resolution: Tuple[int, int] = (48, 48)
) -> Tuple[List[QualityMetrics], dict]:
    """
    Convenience function to assess quality of a dataset
    
    Args:
        image_paths: List of image file paths
        output_csv: Path to save quality metrics CSV
        n_workers: Number of worker processes
        brightness_range: (min, max) acceptable brightness values
        blur_threshold: Minimum Laplacian variance for sharp images
        face_confidence_threshold: Minimum MTCNN confidence score
        min_resolution: Minimum (width, height) in pixels
        
    Returns:
        Tuple of (metrics_list, quality_report)
    """
    # Initialize assessor
    assessor = ImageQualityAssessor(
        brightness_range=brightness_range,
        blur_threshold=blur_threshold,
        face_confidence_threshold=face_confidence_threshold,
        min_resolution=min_resolution
    )
    
    # Assess batch
    metrics_list = assessor.assess_batch(
        image_paths=image_paths,
        n_workers=n_workers,
        save_csv=output_csv
    )
    
    # Generate report
    report = assessor.generate_quality_report(metrics_list)
    
    return metrics_list, report
