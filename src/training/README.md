# Training Module - PyTorch Dataset & DataLoader

## Overview

Module này cung cấp PyTorch Dataset và DataLoader cho việc training emotion recognition models.

## Features

✅ **EmotionDataset Class**
- Load images từ CSV files với emotion labels
- Support cả absolute và relative image paths
- Data augmentation pipeline với albumentations
- Class weights calculation cho imbalanced datasets
- Emotion distribution statistics

✅ **DataLoader Creation**
- Tự động tạo train/val/test DataLoaders
- Auto-split nếu không có validation set (80/20)
- Configurable batch size, num_workers, image size
- Pin memory support cho GPU training

✅ **Data Augmentation**
- **Training**: Aggressive augmentation
  - RandomCrop, HorizontalFlip, Rotate
  - ColorJitter, GaussianBlur, CoarseDropout
- **Validation/Test**: Minimal augmentation
  - Resize và Normalize only

## Quick Start

### 1. Basic Usage

```python
from src.training.dataset import EmotionDataset, create_dataloaders

# Create dataloaders
dataloaders = create_dataloaders(
    csv_path='data/processed/dataset_large_diverse_with_affectnet.csv',
    batch_size=32,
    num_workers=4,
    image_size=(224, 224)
)

# Access dataloaders
train_loader = dataloaders['train']
val_loader = dataloaders['val']
test_loader = dataloaders['test']

# Iterate through batches
for images, labels in train_loader:
    # images: torch.Tensor [batch_size, 3, 224, 224]
    # labels: torch.Tensor [batch_size]
    print(f"Batch: {images.shape}, Labels: {labels.shape}")
    break
```

### 2. Custom Dataset

```python
from src.training.dataset import EmotionDataset

# Create custom dataset
dataset = EmotionDataset(
    csv_path='data/processed/dataset_large_diverse_with_affectnet.csv',
    split='train_set',
    image_size=(224, 224)
)

# Get sample
image, label = dataset[0]
print(f"Image: {image.shape}, Label: {label}")

# Get emotion distribution
dist = dataset.get_emotion_distribution()
print(f"Distribution: {dist}")

# Get class weights for loss function
weights = dataset.get_class_weights()
print(f"Class weights: {weights}")
```

### 3. Custom Augmentation

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.training.dataset import create_dataloaders

# Define custom augmentation
custom_train_transform = A.Compose([
    A.Resize(256, 256),
    A.RandomCrop(224, 224),
    A.HorizontalFlip(p=0.5),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

custom_val_transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

# Create dataloaders with custom transforms
dataloaders = create_dataloaders(
    csv_path='data/processed/dataset_large_diverse_with_affectnet.csv',
    batch_size=32,
    train_transform=custom_train_transform,
    val_transform=custom_val_transform
)
```

## Dataset Statistics

### Available Datasets

| Dataset | Samples | Train | Test | Recommended For |
|---------|---------|-------|------|-----------------|
| `dataset_small_highest_quality_with_affectnet.csv` | 35,373 | 30,626 | 4,747 | Quick testing |
| `dataset_high_quality_balanced_with_affectnet.csv` | 40,626 | 30,626 | 10,000 | Balanced training |
| `dataset_large_diverse_with_affectnet.csv` | 45,965 | 30,626 | 15,339 | **Production** |

### Emotion Distribution (Large Dataset)

| Emotion | Count | Percentage |
|---------|-------|------------|
| Neutral | 11,201 | 24.4% |
| Happy | 11,001 | 23.9% |
| Sad | 7,135 | 15.5% |
| Surprise | 5,658 | 12.3% |
| Angry | 4,085 | 8.9% |
| Fear | 3,531 | 7.7% |
| Disgust | 3,354 | 7.3% |

## Data Augmentation Details

### Training Augmentation Pipeline

```python
A.Compose([
    A.Resize(256, 256),                    # Resize to larger size
    A.RandomCrop(224, 224),                # Random crop to target size
    A.HorizontalFlip(p=0.5),               # 50% chance horizontal flip
    A.Rotate(limit=15, p=0.5),             # Rotate ±15 degrees
    A.ColorJitter(                         # Color variations
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1,
        p=0.5
    ),
    A.GaussianBlur(blur_limit=(3, 7), p=0.3),  # Blur augmentation
    A.CoarseDropout(                       # Random patches dropout
        max_holes=8,
        max_height=16,
        max_width=16,
        p=0.3
    ),
    A.Normalize(                           # ImageNet normalization
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    ToTensorV2()                           # Convert to PyTorch tensor
])
```

### Validation/Test Augmentation Pipeline

```python
A.Compose([
    A.Resize(224, 224),                    # Direct resize
    A.Normalize(                           # ImageNet normalization
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    ToTensorV2()                           # Convert to PyTorch tensor
])
```

## Class Weights for Imbalanced Data

Dataset cung cấp class weights để handle imbalanced classes:

```python
from torch import nn

# Get class weights
dataset = EmotionDataset(csv_path='...', split='train_set')
class_weights = dataset.get_class_weights()

# Use in loss function
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
```

## Testing

Chạy test suite để verify dataset implementation:

```bash
python scripts/test_dataset.py
```

Test suite bao gồm:
1. ✅ Basic dataset loading
2. ✅ DataLoader creation
3. ✅ Data augmentation
4. ✅ Batch visualization
5. ✅ Edge cases (different batch sizes, image sizes)

## Performance Tips

### 1. Optimize DataLoader

```python
dataloaders = create_dataloaders(
    csv_path='...',
    batch_size=32,           # Larger batch = faster training (if GPU memory allows)
    num_workers=4,           # Use 4-8 workers for faster data loading
    image_size=(224, 224)
)
```

### 2. Pin Memory for GPU

```python
# Pin memory is automatically enabled in create_dataloaders()
# This speeds up data transfer to GPU
```

### 3. Prefetch Data

```python
# Use persistent_workers for faster epoch transitions
train_loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True  # Keep workers alive between epochs
)
```

## CSV Format

Dataset expects CSV with following columns:

| Column | Description | Example |
|--------|-------------|---------|
| `image_path` | Path to image (absolute or relative) | `data/raw/rafdb/train_set/images/train_00001.jpg` |
| `emotion` | Emotion label (one of 7 emotions) | `Happy` |
| `split` | Dataset split | `train_set`, `test_set`, `train`, `val`, `test` |
| `source_dataset` | Source dataset name | `rafdb`, `affectnet` |

Optional columns: `expression`, `emotion_name`, `original_label`, `width`, `height`, `file_size`, `quality_score`

## Emotion Label Mapping

```python
EMOTION_LABELS = {
    'Angry': 0,
    'Disgust': 1,
    'Fear': 2,
    'Happy': 3,
    'Sad': 4,
    'Surprise': 5,
    'Neutral': 6
}
```

## Troubleshooting

### Issue: Images not loading

**Solution**: Check image paths in CSV
```python
import pandas as pd
from pathlib import Path

df = pd.read_csv('data/processed/dataset_large_diverse_with_affectnet.csv')
sample = df.sample(10)

for path in sample['image_path']:
    if not Path(path).exists():
        print(f"Missing: {path}")
```

### Issue: Memory errors

**Solution**: Reduce batch size or num_workers
```python
dataloaders = create_dataloaders(
    csv_path='...',
    batch_size=16,      # Reduce from 32
    num_workers=2       # Reduce from 4
)
```

### Issue: Slow data loading

**Solution**: Increase num_workers
```python
dataloaders = create_dataloaders(
    csv_path='...',
    num_workers=8       # Increase for faster loading
)
```

### Issue: CoarseDropout warning

**Solution**: Already fixed in latest version. Update to latest code.

## Next Steps

After dataset is ready:

1. ✅ **Dataset & DataLoader** - COMPLETED
2. ⏭️ **Model Architecture** - Implement base models (Task 9)
3. ⏭️ **Training Pipeline** - Implement training loop (Task 10)
4. ⏭️ **Model Training** - Train models on datasets (Task 11)

## References

- [Albumentations Documentation](https://albumentations.ai/docs/)
- [PyTorch DataLoader](https://pytorch.org/docs/stable/data.html)
- [ImageNet Normalization](https://pytorch.org/vision/stable/models.html)

## Test Results

```
============================================================
ALL TESTS PASSED! ✓
============================================================

Dataset implementation is working correctly.
You can now proceed to model training.
```

**Test Summary:**
- ✅ Dataset loading: 12,271 train samples, 3,068 test samples
- ✅ DataLoader creation: train/val/test splits
- ✅ Batch loading: [16, 3, 224, 224] shape
- ✅ Augmentation: Different outputs for same image
- ✅ Visualization: Saved to `data/reports/dataset_batch_visualization.png`
- ✅ Edge cases: All batch sizes and image sizes work correctly

## Contact

For issues or questions, please refer to the main project README.
