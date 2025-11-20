# Data Cleaner Usage Guide

The Data Cleaner module provides comprehensive functionality for cleaning emotion recognition datasets by removing low-quality images, duplicates, and balancing class distributions.

## Features

1. **Quality-based Cleaning**: Remove or enhance images based on quality metrics
2. **Duplicate Detection**: Remove duplicate images using perceptual hashing
3. **Class Balancing**: Balance emotion class distributions using various strategies
4. **Image Enhancement**: Improve image quality using histogram equalization and denoising
5. **Comprehensive Reporting**: Generate detailed cleaning reports

## Quick Start

### Basic Usage

```python
from src.data.data_cleaner import DataCleaner, clean_dataset_pipeline
import pandas as pd

# Load your dataset
df = pd.read_csv('data/processed/merged_dataset.csv')

# Initialize cleaner
cleaner = DataCleaner()

# Clean dataset (remove poor quality images)
cleaned_df = cleaner.clean_dataset(
    df,
    remove_poor=True,
    enhance_acceptable=False
)

# Remove duplicates
cleaned_df = cleaner.remove_duplicates(cleaned_df)

# Balance classes
balanced_df = cleaner.balance_classes(
    cleaned_df,
    label_column='emotion',
    strategy='undersample'
)

# Save cleaned dataset
balanced_df.to_csv('data/cleaned/cleaned_dataset.csv', index=False)
```

### Complete Pipeline

```python
from src.data.data_cleaner import clean_dataset_pipeline

# Run complete cleaning pipeline
cleaned_df, report = clean_dataset_pipeline(
    input_csv='data/processed/merged_dataset.csv',
    output_csv='data/cleaned/cleaned_dataset.csv',
    remove_poor=True,
    remove_duplicates=True,
    enhance_acceptable=False,
    balance_classes=True,
    balance_strategy='undersample',
    image_path_column='image_path',
    label_column='emotion'
)

# Print report
print(f"Original: {report['original_count']} images")
print(f"Final: {report['final_count']} images")
print(f"Removed: {report['removed_count']} images")
```

## Detailed Usage

### 1. Quality-based Cleaning

Remove poor quality images and optionally enhance acceptable ones:

```python
from src.data.data_cleaner import DataCleaner
from src.data.quality_assessor import ImageQualityAssessor

# Initialize with custom quality thresholds
assessor = ImageQualityAssessor(
    brightness_range=(30, 225),
    blur_threshold=100.0,
    face_confidence_threshold=0.9,
    min_resolution=(48, 48)
)

cleaner = DataCleaner(quality_assessor=assessor)

# Clean dataset
cleaned_df = cleaner.clean_dataset(
    df,
    remove_poor=True,              # Remove 'poor' quality images
    enhance_acceptable=True,        # Enhance 'acceptable' quality images
    image_path_column='image_path',
    output_dir='data/enhanced'      # Directory for enhanced images
)
```

**Quality Levels:**
- **Good**: No quality issues detected
- **Acceptable**: 1-2 minor quality issues (can be enhanced)
- **Poor**: 3+ quality issues (should be removed)

### 2. Image Enhancement

Enhance individual images or batches:

```python
# Enhance a single image
enhanced_img = cleaner.enhance_image('path/to/image.jpg')

# Save enhanced image
import cv2
cv2.imwrite('path/to/enhanced_image.jpg', enhanced_img)
```

**Enhancement Operations:**
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Denoising using Non-Local Means
- LAB color space processing for better results

### 3. Duplicate Removal

Remove duplicate images using perceptual hashing:

```python
# Remove duplicates
cleaned_df = cleaner.remove_duplicates(
    df,
    image_path_column='image_path',
    hash_size=8,                    # Perceptual hash size
    similarity_threshold=5          # Max hamming distance for duplicates
)
```

**Parameters:**
- `hash_size`: Size of perceptual hash (8 or 16 recommended)
- `similarity_threshold`: Maximum hamming distance to consider images as duplicates
  - 0: Exact duplicates only
  - 5: Very similar images (recommended)
  - 10: Moderately similar images

### 4. Class Balancing

Balance emotion class distributions:

```python
# Undersample (reduce majority classes)
balanced_df = cleaner.balance_classes(
    df,
    label_column='emotion',
    strategy='undersample',
    target_count=None,              # Use minimum class count
    random_state=42
)

# Oversample (increase minority classes)
balanced_df = cleaner.balance_classes(
    df,
    label_column='emotion',
    strategy='oversample',
    target_count=None,              # Use maximum class count
    random_state=42
)

# Custom target count
balanced_df = cleaner.balance_classes(
    df,
    label_column='emotion',
    strategy='undersample',
    target_count=5000,              # Target 5000 samples per class
    random_state=42
)
```

**Strategies:**
- **undersample**: Randomly remove samples from majority classes
- **oversample**: Randomly duplicate samples from minority classes
- **smote**: Synthetic Minority Over-sampling (requires feature extraction)

### 5. Cleaning Reports

Generate comprehensive cleaning reports:

```python
# Generate report
report = cleaner.generate_cleaning_report(
    original_df=original_df,
    cleaned_df=cleaned_df,
    label_column='emotion',
    removed_poor=50,
    removed_duplicates=30,
    enhanced_count=100
)

# Access report data
print(f"Original count: {report['original_count']}")
print(f"Final count: {report['final_count']}")
print(f"Removed percentage: {report['removed_percentage']:.1f}%")
print(f"Class distribution before: {report['class_distribution']['before']}")
print(f"Class distribution after: {report['class_distribution']['after']}")
```

## Command-line Usage

Create a script to clean datasets from command line:

```python
# scripts/clean_dataset.py
import argparse
from src.data.data_cleaner import clean_dataset_pipeline

def main():
    parser = argparse.ArgumentParser(description='Clean emotion dataset')
    parser.add_argument('--input', required=True, help='Input CSV file')
    parser.add_argument('--output', required=True, help='Output CSV file')
    parser.add_argument('--remove-poor', action='store_true', help='Remove poor quality images')
    parser.add_argument('--remove-duplicates', action='store_true', help='Remove duplicates')
    parser.add_argument('--enhance', action='store_true', help='Enhance acceptable images')
    parser.add_argument('--balance', action='store_true', help='Balance classes')
    parser.add_argument('--strategy', default='undersample', choices=['undersample', 'oversample'])
    
    args = parser.parse_args()
    
    cleaned_df, report = clean_dataset_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        remove_poor=args.remove_poor,
        remove_duplicates=args.remove_duplicates,
        enhance_acceptable=args.enhance,
        balance_classes=args.balance,
        balance_strategy=args.strategy
    )
    
    print("Cleaning complete!")

if __name__ == '__main__':
    main()
```

Run from command line:

```bash
python scripts/clean_dataset.py \
    --input data/processed/merged_dataset.csv \
    --output data/cleaned/cleaned_dataset.csv \
    --remove-poor \
    --remove-duplicates \
    --balance \
    --strategy undersample
```

## Best Practices

### 1. Cleaning Order

Recommended order of operations:

1. **Quality Assessment**: First assess all images
2. **Remove Poor Quality**: Remove images that can't be salvaged
3. **Remove Duplicates**: Remove duplicate images
4. **Enhance**: Optionally enhance acceptable quality images
5. **Balance Classes**: Finally balance class distributions

### 2. Quality Thresholds

Adjust thresholds based on your dataset:

```python
# Strict thresholds (higher quality, fewer images)
assessor = ImageQualityAssessor(
    brightness_range=(40, 215),
    blur_threshold=150.0,
    face_confidence_threshold=0.95,
    min_resolution=(64, 64)
)

# Lenient thresholds (lower quality, more images)
assessor = ImageQualityAssessor(
    brightness_range=(20, 235),
    blur_threshold=50.0,
    face_confidence_threshold=0.85,
    min_resolution=(48, 48)
)
```

### 3. Balancing Strategy

Choose strategy based on dataset size:

- **Small dataset (<10K images)**: Use **oversample** to increase data
- **Large dataset (>50K images)**: Use **undersample** to reduce training time
- **Medium dataset**: Consider keeping imbalanced or use weighted loss

### 4. Enhancement

Only enhance when necessary:

- Enable enhancement for datasets with many acceptable quality images
- Disable for high-quality datasets (RAF-DB, AffectNet)
- Consider computational cost (enhancement is slow)

## Performance Considerations

### Memory Usage

For large datasets (>100K images):

```python
# Process in chunks
chunk_size = 10000
chunks = []

for i in range(0, len(df), chunk_size):
    chunk = df.iloc[i:i+chunk_size]
    cleaned_chunk = cleaner.clean_dataset(chunk, remove_poor=True)
    chunks.append(cleaned_chunk)

cleaned_df = pd.concat(chunks, ignore_index=True)
```

### Speed Optimization

```python
# Use multiprocessing for quality assessment
from src.data.quality_assessor import ImageQualityAssessor

assessor = ImageQualityAssessor()
metrics = assessor.assess_batch(
    image_paths,
    n_workers=8  # Use more workers for faster processing
)
```

## Examples

### Example 1: Clean FER2013 Dataset

```python
from src.data.data_cleaner import clean_dataset_pipeline

# FER2013 has low resolution and noisy labels
cleaned_df, report = clean_dataset_pipeline(
    input_csv='data/processed/fer2013_prepared.csv',
    output_csv='data/cleaned/fer2013_cleaned.csv',
    remove_poor=True,           # Remove poor quality
    remove_duplicates=True,     # Remove duplicates
    enhance_acceptable=True,    # Enhance acceptable images
    balance_classes=True,       # Balance classes
    balance_strategy='oversample',  # Oversample to increase data
    enhanced_output_dir='data/enhanced/fer2013'
)
```

### Example 2: Clean AffectNet Dataset

```python
# AffectNet is high quality but imbalanced
cleaned_df, report = clean_dataset_pipeline(
    input_csv='data/processed/affectnet_prepared.csv',
    output_csv='data/cleaned/affectnet_cleaned.csv',
    remove_poor=True,           # Remove poor quality
    remove_duplicates=True,     # Remove duplicates
    enhance_acceptable=False,   # Don't enhance (already high quality)
    balance_classes=True,       # Balance classes
    balance_strategy='undersample'  # Undersample to reduce size
)
```

### Example 3: Merge and Clean Multiple Datasets

```python
import pandas as pd
from src.data.data_cleaner import DataCleaner

# Load multiple datasets
fer2013 = pd.read_csv('data/processed/fer2013_prepared.csv')
affectnet = pd.read_csv('data/processed/affectnet_prepared.csv')
rafdb = pd.read_csv('data/processed/rafdb_prepared.csv')

# Merge datasets
merged_df = pd.concat([fer2013, affectnet, rafdb], ignore_index=True)

# Clean merged dataset
cleaner = DataCleaner()

# Remove poor quality
cleaned_df = cleaner.clean_dataset(merged_df, remove_poor=True)

# Remove duplicates (important for merged datasets!)
cleaned_df = cleaner.remove_duplicates(cleaned_df)

# Balance classes
balanced_df = cleaner.balance_classes(
    cleaned_df,
    strategy='undersample',
    target_count=10000  # 10K samples per emotion
)

# Save
balanced_df.to_csv('data/cleaned/merged_cleaned_balanced.csv', index=False)
```

## Troubleshooting

### Issue: Out of Memory

**Solution**: Process in smaller chunks or reduce number of workers

```python
# Reduce workers
metrics = assessor.assess_batch(image_paths, n_workers=2)

# Or process in chunks (see Performance Considerations)
```

### Issue: Enhancement Too Slow

**Solution**: Disable enhancement or process in parallel

```python
# Disable enhancement
cleaned_df = cleaner.clean_dataset(df, enhance_acceptable=False)

# Or enhance only critical images
```

### Issue: Too Many Images Removed

**Solution**: Adjust quality thresholds

```python
# Use more lenient thresholds
assessor = ImageQualityAssessor(
    brightness_range=(20, 235),
    blur_threshold=50.0,
    face_confidence_threshold=0.85
)
```

## Related Modules

- **quality_assessor.py**: Assess image quality metrics
- **dataset_aggregator.py**: Merge multiple datasets
- **label_harmonizer.py**: Harmonize emotion labels

## Requirements

```
opencv-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
pillow>=10.0.0
imagehash>=4.3.0
tqdm>=4.65.0
facenet-pytorch>=2.5.0
torch>=2.0.0
```

## References

- Perceptual Hashing: http://www.hackerfactor.com/blog/index.php?/archives/432-Looks-Like-It.html
- CLAHE: https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html
- Non-Local Means Denoising: https://docs.opencv.org/4.x/d5/d69/tutorial_py_non_local_means.html
