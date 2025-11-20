"""
Data Cleaning Module

This module provides functionality to clean datasets by removing or enhancing
low-quality images, removing duplicates, and balancing class distributions.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import imagehash
from PIL import Image
from tqdm import tqdm
from collections import Counter
import shutil

from .quality_assessor import ImageQualityAssessor, QualityMetrics


@dataclass
class CleaningReport:
    """Data class to store cleaning operation results"""
    original_count: int
    final_count: int
    removed_poor_quality: int
    removed_duplicates: int
    enhanced_images: int
    balanced_adjustments: Dict[str, int]
    quality_before: Dict[str, Any]
    quality_after: Dict[str, Any]


class DataCleaner:
    """
    Clean datasets by:
    - Removing low-quality images
    - Enhancing acceptable quality images
    - Removing duplicate images
    - Balancing class distributions
    """
    
    def __init__(self, quality_assessor: Optional[ImageQualityAssessor] = None):
        """
        Initialize the DataCleaner
        
        Args:
            quality_assessor: ImageQualityAssessor instance. Creates default if None.
        """
        if quality_assessor is None:
            self.quality_assessor = ImageQualityAssessor()
        else:
            self.quality_assessor = quality_assessor
    
    def clean_dataset(
        self,
        df: pd.DataFrame,
        remove_poor: bool = True,
        enhance_acceptable: bool = False,
        image_path_column: str = 'image_path',
        output_dir: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Clean dataset by removing poor quality images and optionally enhancing others
        
        Args:
            df: DataFrame with image paths and metadata
            remove_poor: Remove images with 'poor' quality rating
            enhance_acceptable: Apply enhancement to 'acceptable' quality images
            image_path_column: Name of column containing image paths
            output_dir: Directory to save enhanced images (required if enhance_acceptable=True)
            
        Returns:
            Cleaned DataFrame
        """
        if image_path_column not in df.columns:
            raise ValueError(f"Column '{image_path_column}' not found in DataFrame")
        
        if enhance_acceptable and output_dir is None:
            raise ValueError("output_dir must be specified when enhance_acceptable=True")
        
        print(f"Starting dataset cleaning...")
        print(f"Original dataset size: {len(df)} images")
        
        # Get image paths
        image_paths = df[image_path_column].tolist()
        
        # Assess quality if not already done
        print("Assessing image quality...")
        metrics_list = self.quality_assessor.assess_batch(image_paths)
        
        # Create quality lookup
        quality_map = {m.image_path: m for m in metrics_list}
        
        # Filter and enhance
        kept_indices = []
        enhanced_count = 0
        
        if output_dir and enhance_acceptable:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Cleaning dataset"):
            img_path = row[image_path_column]
            metrics = quality_map.get(img_path)
            
            if metrics is None:
                continue
            
            # Skip poor quality images if requested
            if remove_poor and metrics.overall_quality == 'poor':
                continue
            
            # Enhance acceptable quality images if requested
            if enhance_acceptable and metrics.overall_quality == 'acceptable':
                try:
                    enhanced_img = self.enhance_image(img_path)
                    
                    # Save enhanced image
                    output_path = Path(output_dir) / Path(img_path).name
                    cv2.imwrite(str(output_path), enhanced_img)
                    
                    # Update path in dataframe
                    df.at[idx, image_path_column] = str(output_path)
                    enhanced_count += 1
                except Exception as e:
                    print(f"Warning: Failed to enhance {img_path}: {e}")
            
            kept_indices.append(idx)
        
        # Create cleaned dataframe
        cleaned_df = df.loc[kept_indices].reset_index(drop=True)
        
        removed_count = len(df) - len(cleaned_df)
        print(f"Removed {removed_count} poor quality images")
        if enhance_acceptable:
            print(f"Enhanced {enhanced_count} acceptable quality images")
        print(f"Final dataset size: {len(cleaned_df)} images")
        
        return cleaned_df
    
    def enhance_image(self, image_path: str) -> np.ndarray:
        """
        Enhance image quality using histogram equalization and denoising
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Enhanced image as numpy array
        """
        # Load image
        image = cv2.imread(image_path)
        
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Convert to LAB color space for better enhancement
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        # Merge channels back
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        # Apply denoising
        enhanced = cv2.fastNlMeansDenoisingColored(
            enhanced,
            None,
            h=10,
            hColor=10,
            templateWindowSize=7,
            searchWindowSize=21
        )
        
        return enhanced
    
    def remove_duplicates(
        self,
        df: pd.DataFrame,
        image_path_column: str = 'image_path',
        hash_size: int = 8,
        similarity_threshold: int = 5
    ) -> pd.DataFrame:
        """
        Remove duplicate images using perceptual hashing
        
        Args:
            df: DataFrame with image paths
            image_path_column: Name of column containing image paths
            hash_size: Size of perceptual hash (default: 8)
            similarity_threshold: Maximum hamming distance to consider duplicates (default: 5)
            
        Returns:
            DataFrame with duplicates removed
        """
        print(f"Removing duplicates from {len(df)} images...")
        
        if image_path_column not in df.columns:
            raise ValueError(f"Column '{image_path_column}' not found in DataFrame")
        
        # Compute perceptual hashes
        hashes = {}
        hash_to_indices = {}
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Computing hashes"):
            img_path = row[image_path_column]
            
            try:
                # Load image and compute perceptual hash
                img = Image.open(img_path)
                img_hash = imagehash.phash(img, hash_size=hash_size)
                
                hashes[idx] = img_hash
                
                # Group by hash
                hash_str = str(img_hash)
                if hash_str not in hash_to_indices:
                    hash_to_indices[hash_str] = []
                hash_to_indices[hash_str].append(idx)
                
            except Exception as e:
                print(f"Warning: Failed to hash {img_path}: {e}")
                continue
        
        # Find duplicates based on similarity threshold
        keep_indices = set()
        duplicate_groups = []
        processed = set()
        
        for idx, img_hash in tqdm(hashes.items(), desc="Finding duplicates"):
            if idx in processed:
                continue
            
            # Find similar images
            similar_indices = [idx]
            
            for other_idx, other_hash in hashes.items():
                if other_idx == idx or other_idx in processed:
                    continue
                
                # Calculate hamming distance
                distance = img_hash - other_hash
                
                if distance <= similarity_threshold:
                    similar_indices.append(other_idx)
                    processed.add(other_idx)
            
            # Keep the first image from each duplicate group
            keep_indices.add(idx)
            processed.add(idx)
            
            if len(similar_indices) > 1:
                duplicate_groups.append(similar_indices)
        
        # Create cleaned dataframe
        cleaned_df = df.loc[list(keep_indices)].reset_index(drop=True)
        
        duplicates_removed = len(df) - len(cleaned_df)
        print(f"Removed {duplicates_removed} duplicate images")
        print(f"Found {len(duplicate_groups)} duplicate groups")
        print(f"Final dataset size: {len(cleaned_df)} images")
        
        return cleaned_df
    
    def balance_classes(
        self,
        df: pd.DataFrame,
        label_column: str = 'emotion',
        strategy: str = 'undersample',
        target_count: Optional[int] = None,
        random_state: int = 42
    ) -> pd.DataFrame:
        """
        Balance class distributions using various strategies
        
        Args:
            df: DataFrame with labels
            label_column: Name of column containing class labels
            strategy: Balancing strategy ('undersample', 'oversample', or 'smote')
            target_count: Target number of samples per class (None = use minimum/maximum)
            random_state: Random seed for reproducibility
            
        Returns:
            Balanced DataFrame
        """
        if label_column not in df.columns:
            raise ValueError(f"Column '{label_column}' not found in DataFrame")
        
        print(f"Balancing classes using '{strategy}' strategy...")
        
        # Get class distribution
        class_counts = df[label_column].value_counts().to_dict()
        print(f"Original class distribution: {class_counts}")
        
        if strategy == 'undersample':
            balanced_df = self._undersample(df, label_column, target_count, random_state)
        elif strategy == 'oversample':
            balanced_df = self._oversample(df, label_column, target_count, random_state)
        elif strategy == 'smote':
            # SMOTE requires feature vectors, not just image paths
            # For now, use oversample as fallback
            print("Warning: SMOTE requires feature extraction. Using oversample instead.")
            balanced_df = self._oversample(df, label_column, target_count, random_state)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        # Get new class distribution
        new_class_counts = balanced_df[label_column].value_counts().to_dict()
        print(f"Balanced class distribution: {new_class_counts}")
        print(f"Final dataset size: {len(balanced_df)} images")
        
        return balanced_df
    
    def _undersample(
        self,
        df: pd.DataFrame,
        label_column: str,
        target_count: Optional[int],
        random_state: int
    ) -> pd.DataFrame:
        """Undersample majority classes"""
        class_counts = df[label_column].value_counts()
        
        # Determine target count
        if target_count is None:
            target_count = class_counts.min()
        
        # Sample from each class
        balanced_dfs = []
        for label in class_counts.index:
            class_df = df[df[label_column] == label]
            
            if len(class_df) > target_count:
                # Undersample
                sampled_df = class_df.sample(n=target_count, random_state=random_state)
            else:
                # Keep all samples
                sampled_df = class_df
            
            balanced_dfs.append(sampled_df)
        
        # Combine and shuffle
        balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        balanced_df = balanced_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        return balanced_df
    
    def _oversample(
        self,
        df: pd.DataFrame,
        label_column: str,
        target_count: Optional[int],
        random_state: int
    ) -> pd.DataFrame:
        """Oversample minority classes"""
        class_counts = df[label_column].value_counts()
        
        # Determine target count
        if target_count is None:
            target_count = class_counts.max()
        
        # Sample from each class
        balanced_dfs = []
        for label in class_counts.index:
            class_df = df[df[label_column] == label]
            
            if len(class_df) < target_count:
                # Oversample with replacement
                sampled_df = class_df.sample(
                    n=target_count,
                    replace=True,
                    random_state=random_state
                )
            else:
                # Keep all samples
                sampled_df = class_df
            
            balanced_dfs.append(sampled_df)
        
        # Combine and shuffle
        balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        balanced_df = balanced_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        return balanced_df
    
    def generate_cleaning_report(
        self,
        original_df: pd.DataFrame,
        cleaned_df: pd.DataFrame,
        label_column: str = 'emotion',
        removed_poor: int = 0,
        removed_duplicates: int = 0,
        enhanced_count: int = 0
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive cleaning report
        
        Args:
            original_df: Original DataFrame before cleaning
            cleaned_df: Cleaned DataFrame after cleaning
            label_column: Name of column containing class labels
            removed_poor: Number of poor quality images removed
            removed_duplicates: Number of duplicate images removed
            enhanced_count: Number of images enhanced
            
        Returns:
            Dictionary with cleaning statistics
        """
        original_count = len(original_df)
        final_count = len(cleaned_df)
        
        # Calculate class distribution changes
        original_dist = original_df[label_column].value_counts().to_dict() if label_column in original_df.columns else {}
        final_dist = cleaned_df[label_column].value_counts().to_dict() if label_column in cleaned_df.columns else {}
        
        # Calculate balanced adjustments
        balanced_adjustments = {}
        for label in set(list(original_dist.keys()) + list(final_dist.keys())):
            original = original_dist.get(label, 0)
            final = final_dist.get(label, 0)
            balanced_adjustments[label] = final - original
        
        report = {
            'original_count': original_count,
            'final_count': final_count,
            'removed_count': original_count - final_count,
            'removed_percentage': ((original_count - final_count) / original_count * 100) if original_count > 0 else 0,
            'removed_poor_quality': removed_poor,
            'removed_duplicates': removed_duplicates,
            'enhanced_images': enhanced_count,
            'balanced_adjustments': balanced_adjustments,
            'class_distribution': {
                'before': original_dist,
                'after': final_dist
            }
        }
        
        return report


def clean_dataset_pipeline(
    input_csv: str,
    output_csv: str,
    remove_poor: bool = True,
    remove_duplicates: bool = True,
    enhance_acceptable: bool = False,
    balance_classes: bool = False,
    balance_strategy: str = 'undersample',
    enhanced_output_dir: Optional[str] = None,
    image_path_column: str = 'image_path',
    label_column: str = 'emotion'
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Complete data cleaning pipeline
    
    Args:
        input_csv: Path to input CSV file
        output_csv: Path to save cleaned CSV file
        remove_poor: Remove poor quality images
        remove_duplicates: Remove duplicate images
        enhance_acceptable: Enhance acceptable quality images
        balance_classes: Balance class distributions
        balance_strategy: Strategy for balancing ('undersample', 'oversample', 'smote')
        enhanced_output_dir: Directory to save enhanced images
        image_path_column: Name of column containing image paths
        label_column: Name of column containing class labels
        
    Returns:
        Tuple of (cleaned_df, cleaning_report)
    """
    print("=" * 60)
    print("DATA CLEANING PIPELINE")
    print("=" * 60)
    
    # Load dataset
    print(f"\nLoading dataset from: {input_csv}")
    df = pd.read_csv(input_csv)
    original_df = df.copy()
    print(f"Loaded {len(df)} images")
    
    # Initialize cleaner
    cleaner = DataCleaner()
    
    # Track cleaning operations
    removed_poor_count = 0
    removed_dup_count = 0
    enhanced_count = 0
    
    # Step 1: Clean dataset (remove poor quality and enhance)
    if remove_poor or enhance_acceptable:
        print("\n" + "=" * 60)
        print("STEP 1: Quality-based cleaning")
        print("=" * 60)
        
        before_count = len(df)
        df = cleaner.clean_dataset(
            df,
            remove_poor=remove_poor,
            enhance_acceptable=enhance_acceptable,
            image_path_column=image_path_column,
            output_dir=enhanced_output_dir
        )
        removed_poor_count = before_count - len(df)
    
    # Step 2: Remove duplicates
    if remove_duplicates:
        print("\n" + "=" * 60)
        print("STEP 2: Duplicate removal")
        print("=" * 60)
        
        before_count = len(df)
        df = cleaner.remove_duplicates(df, image_path_column=image_path_column)
        removed_dup_count = before_count - len(df)
    
    # Step 3: Balance classes
    if balance_classes:
        print("\n" + "=" * 60)
        print("STEP 3: Class balancing")
        print("=" * 60)
        
        df = cleaner.balance_classes(
            df,
            label_column=label_column,
            strategy=balance_strategy
        )
    
    # Generate cleaning report
    print("\n" + "=" * 60)
    print("GENERATING REPORT")
    print("=" * 60)
    
    report = cleaner.generate_cleaning_report(
        original_df,
        df,
        label_column=label_column,
        removed_poor=removed_poor_count,
        removed_duplicates=removed_dup_count,
        enhanced_count=enhanced_count
    )
    
    # Save cleaned dataset
    print(f"\nSaving cleaned dataset to: {output_csv}")
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    
    # Print summary
    print("\n" + "=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)
    print(f"Original images: {report['original_count']}")
    print(f"Final images: {report['final_count']}")
    print(f"Removed: {report['removed_count']} ({report['removed_percentage']:.1f}%)")
    print(f"  - Poor quality: {report['removed_poor_quality']}")
    print(f"  - Duplicates: {report['removed_duplicates']}")
    print(f"Enhanced: {report['enhanced_images']}")
    
    if balance_classes:
        print(f"\nClass distribution changes:")
        for label, change in report['balanced_adjustments'].items():
            sign = '+' if change >= 0 else ''
            print(f"  {label}: {sign}{change}")
    
    print("=" * 60)
    
    return df, report
