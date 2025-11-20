# Image Quality Assessor Usage Guide

## Overview

The `ImageQualityAssessor` module provides functionality to assess the quality of facial emotion images based on multiple metrics:

- **Brightness Check**: Detects images that are too dark (<30) or too bright (>225)
- **Blur Detection**: Uses Laplacian variance to detect blurry images (<100)
- **Face Detection Quality**: Uses MTCNN to verify face confidence (threshold: 0.9)
- **Resolution Check**: Flags images below minimum resolution (default: 48x48)

## Quick Start

### Single Image Assessment

```python
from src.data.quality_assessor import ImageQualityAssessor

# Initialize assessor
assessor = ImageQualityAssessor()

# Assess a single image
metrics = assessor.assess_image("path/to/image.jpg")

print(f"Brightness: {metrics.brightness}")
print(f"Blur Score: {metrics.blur_score}")
print(f"Face Confidence: {metrics.face_confidence}")
print(f"Overall Quality: {metrics.overall_quality}")
```

### Batch Assessment

```python
from src.data.quality_assessor import assess_dataset_quality

# Assess multiple images
image_paths = ["img1.jpg", "img2.jpg", "img3.jpg"]
metrics_list, report = assess_dataset_quality(
    image_paths=image_paths,
    output_csv="quality_metrics.csv",
    n_workers=4  # Use 4 worker processes
)

# Print summary report
print(f"Good: {report['quality_distribution']['good']}")
print(f"Acceptable: {report['quality_distribution']['acceptable']}")
print(f"Poor: {report['quality_distribution']['poor']}")
```

### Filtering Low Quality Images

```python
from src.data.quality_assessor import ImageQualityAssessor

assessor = ImageQualityAssessor()

# Assess images
metrics_list = [assessor.assess_image(path) for path in image_paths]

# Filter out poor quality images
good_images = assessor.filter_low_quality(
    metrics_list,
    remove_poor=True,
    remove_acceptable=False
)

print(f"Kept {len(good_images)} out of {len(image_paths)} images")
```

## Configuration

You can customize the quality thresholds:

```python
assessor = ImageQualityAssessor(
    brightness_range=(30, 225),      # Min/max brightness
    blur_threshold=100.0,            # Minimum Laplacian variance
    face_confidence_threshold=0.9,   # Minimum MTCNN confidence
    min_resolution=(48, 48),         # Minimum width/height
    device='cuda'                    # Use GPU for face detection
)
```

## Output Format

### QualityMetrics Object

```python
@dataclass
class QualityMetrics:
    image_path: str
    brightness: float              # Mean pixel value (0-255)
    blur_score: float             # Laplacian variance
    face_confidence: float        # MTCNN confidence (0-1)
    resolution: Tuple[int, int]   # (width, height)
    is_too_dark: bool
    is_too_bright: bool
    is_blurry: bool
    is_low_resolution: bool
    overall_quality: str          # 'good', 'acceptable', 'poor'
```

### CSV Output

The CSV file contains the following columns:
- `image_path`: Path to the image
- `brightness`: Mean brightness value
- `blur_score`: Laplacian variance score
- `face_confidence`: MTCNN confidence score
- `width`: Image width in pixels
- `height`: Image height in pixels
- `is_too_dark`: Boolean flag
- `is_too_bright`: Boolean flag
- `is_blurry`: Boolean flag
- `is_low_resolution`: Boolean flag
- `overall_quality`: 'good', 'acceptable', or 'poor'

## Quality Classification

Images are classified into three categories:

- **Good**: No quality issues detected
- **Acceptable**: 1-2 quality issues detected
- **Poor**: 3+ quality issues detected

Quality issues include:
1. Too dark (brightness < 30)
2. Too bright (brightness > 225)
3. Blurry (Laplacian variance < 100)
4. Low resolution (< 48x48 pixels)
5. Low face confidence (< 0.9)

## Performance

- **Single Image**: ~1 second per image (with face detection)
- **Batch Processing**: Uses multiprocessing for parallel assessment
- **Default Workers**: 4-8 workers based on CPU count
- **GPU Acceleration**: Automatically uses CUDA if available for face detection

## Example: Dataset Cleaning Pipeline

```python
from src.data.quality_assessor import assess_dataset_quality
import pandas as pd

# 1. Load dataset
df = pd.read_csv("dataset.csv")
image_paths = df['image_path'].tolist()

# 2. Assess quality
metrics_list, report = assess_dataset_quality(
    image_paths=image_paths,
    output_csv="quality_metrics.csv",
    n_workers=8
)

# 3. Print report
print(f"Total images: {report['total_images']}")
print(f"Good quality: {report['quality_distribution']['good_percentage']:.1f}%")
print(f"Poor quality: {report['quality_distribution']['poor_percentage']:.1f}%")

# 4. Filter dataset
assessor = ImageQualityAssessor()
good_images = assessor.filter_low_quality(metrics_list, remove_poor=True)

# 5. Update dataset
df_clean = df[df['image_path'].isin(good_images)]
df_clean.to_csv("dataset_cleaned.csv", index=False)

print(f"Removed {len(df) - len(df_clean)} low quality images")
```

## Requirements

- OpenCV (cv2)
- NumPy
- Pandas
- PyTorch
- facenet-pytorch (for MTCNN)
- tqdm (for progress bars)

## Notes

- Face detection is the slowest operation (~0.5-1s per image)
- Consider using GPU for faster face detection on large datasets
- Corrupted images are handled gracefully and marked as 'poor' quality
- Progress bars show real-time assessment status
