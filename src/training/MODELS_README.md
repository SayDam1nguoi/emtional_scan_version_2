# BaseEmotionModel - Model Architectures

This module provides base emotion recognition model architectures with support for multiple backbones, transfer learning, and 7-class emotion classification.

## Features

- **Multiple Backbones**: EfficientNet-B2, EfficientNet-B3, ResNet-101, Vision Transformer (ViT-B/16)
- **Pre-trained Weights**: Load ImageNet pre-trained weights from torchvision
- **Transfer Learning**: Freeze/unfreeze backbone layers for efficient training
- **Regularization**: Dropout (p=0.3) and Batch Normalization layers
- **7-Class Output**: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

## Quick Start

### Basic Usage

```python
from training.models import create_model

# Create EfficientNet-B2 model
model = create_model('efficientnet_b2', pretrained=True)

# Forward pass
import torch
images = torch.randn(4, 3, 224, 224)  # Batch of 4 images
outputs = model(images)  # Shape: (4, 7)

# Get predictions
probs = torch.softmax(outputs, dim=1)
predictions = torch.argmax(probs, dim=1)
```

### Supported Backbones

```python
# EfficientNet-B2 (8.4M params) - Recommended for balanced performance
model = create_model('efficientnet_b2', pretrained=True)

# EfficientNet-B3 (11.5M params) - Better accuracy, slightly slower
model = create_model('efficientnet_b3', pretrained=True)

# ResNet-101 (43.6M params) - Strong baseline
model = create_model('resnet101', pretrained=True)

# Vision Transformer (86.2M params) - Best accuracy, requires more data
model = create_model('vit_b16', pretrained=True)
```

### Convenience Functions

```python
from training.models import (
    create_efficientnet_b2,
    create_efficientnet_b3,
    create_resnet101,
    create_vit_b16
)

# Quick model creation
model = create_efficientnet_b2(pretrained=True)
```

## Transfer Learning

### Two-Stage Training (Recommended)

**Stage 1: Train classifier only (frozen backbone)**

```python
# Create model with frozen backbone
model = create_model('efficientnet_b2', pretrained=True, freeze_backbone=True)

# Only classifier parameters are trainable
optimizer = torch.optim.Adam(model.get_trainable_params(), lr=0.001)

# Train for 5-10 epochs
# ...
```

**Stage 2: Fine-tune entire model**

```python
# Unfreeze backbone
model.unfreeze_backbone()

# All parameters are now trainable
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)  # Lower LR

# Train for 10-20 more epochs
# ...
```

### Check Frozen State

```python
# Check if backbone is frozen
is_frozen = model.is_backbone_frozen()

# Count parameters
params = model.count_parameters()
print(f"Total: {params['total']:,}")
print(f"Trainable: {params['trainable']:,}")
print(f"Frozen: {params['frozen']:,}")
```

## Model Architecture

### Classifier Head

All models use the same classifier architecture:

```
Input (features from backbone)
    ↓
BatchNorm1d
    ↓
Dropout(p=0.3)
    ↓
Linear(feature_dim → 512)
    ↓
ReLU
    ↓
BatchNorm1d
    ↓
Dropout(p=0.3)
    ↓
Linear(512 → 7)
    ↓
Output (logits)
```

### Feature Dimensions

| Backbone | Feature Dimension | Total Parameters |
|----------|------------------|------------------|
| EfficientNet-B2 | 1408 | 8.4M |
| EfficientNet-B3 | 1536 | 11.5M |
| ResNet-101 | 2048 | 43.6M |
| ViT-B/16 | 768 | 86.2M |

## Training Example

```python
import torch
from torch.utils.data import DataLoader
from training.models import create_model
from training.dataset import EmotionDataset

# Create model
model = create_model('efficientnet_b2', pretrained=True, freeze_backbone=True)
model = model.cuda()

# Setup training
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.get_trainable_params(), lr=0.001)

# Training loop
model.train()
for epoch in range(10):
    for images, labels in train_loader:
        images, labels = images.cuda(), labels.cuda()
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

## Saving and Loading Models

### Save Model

```python
# Save model checkpoint
torch.save({
    'model_state_dict': model.state_dict(),
    'backbone': model.backbone_name,
    'num_classes': model.num_classes,
    'dropout_p': model.dropout_p,
    'epoch': epoch,
    'optimizer_state_dict': optimizer.state_dict(),
}, 'checkpoint.pth')
```

### Load Model

```python
# Load checkpoint
checkpoint = torch.load('checkpoint.pth')

# Create model with same architecture
model = create_model(
    backbone=checkpoint['backbone'],
    pretrained=False,
    dropout_p=checkpoint['dropout_p'],
    num_classes=checkpoint['num_classes']
)

# Load weights
model.load_state_dict(checkpoint['model_state_dict'])
```

## Model Summary

```python
# Print detailed model information
model.summary()
```

Output:
```
======================================================================
BaseEmotionModel Summary
======================================================================
Backbone: efficientnet_b2
Feature dimension: 1408
Number of classes: 7
Dropout probability: 0.3
Backbone frozen: False

Parameters:
  Total:     8,429,833
  Trainable: 8,429,833
  Frozen:    0

Classifier architecture:
Sequential(
  (0): BatchNorm1d(1408, ...)
  (1): Dropout(p=0.3, ...)
  (2): Linear(in_features=1408, out_features=512, ...)
  (3): ReLU(inplace=True)
  (4): BatchNorm1d(512, ...)
  (5): Dropout(p=0.3, ...)
  (6): Linear(in_features=512, out_features=7, ...)
)
======================================================================
```

## Advanced Configuration

### Custom Dropout

```python
# Higher dropout for more regularization
model = create_model('efficientnet_b2', dropout_p=0.5)

# Lower dropout for less regularization
model = create_model('efficientnet_b2', dropout_p=0.2)
```

### Custom Number of Classes

```python
# For different emotion sets (not recommended, breaks compatibility)
model = create_model('efficientnet_b2', num_classes=8)
```

## Emotion Classes

The model outputs logits for 7 emotion classes:

| Index | Emotion | Description |
|-------|---------|-------------|
| 0 | Angry | Anger, frustration |
| 1 | Disgust | Disgust, contempt |
| 2 | Fear | Fear, anxiety |
| 3 | Happy | Happiness, joy |
| 4 | Sad | Sadness, sorrow |
| 5 | Surprise | Surprise, shock |
| 6 | Neutral | Neutral expression |

Access emotion names:
```python
emotions = model.EMOTIONS
# ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
```

## Performance Tips

### GPU Acceleration

```python
# Move model to GPU
model = model.cuda()

# Or use device-agnostic code
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
```

### Mixed Precision Training

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for images, labels in train_loader:
    images, labels = images.cuda(), labels.cuda()
    
    # Forward pass with autocast
    with autocast():
        outputs = model(images)
        loss = criterion(outputs, labels)
    
    # Backward pass with scaler
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### Batch Size Recommendations

| Backbone | GPU Memory | Recommended Batch Size |
|----------|-----------|------------------------|
| EfficientNet-B2 | 8GB | 32-64 |
| EfficientNet-B3 | 8GB | 24-48 |
| ResNet-101 | 8GB | 16-32 |
| ViT-B/16 | 8GB | 8-16 |

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
```

## Demo Script

Run the demo script to see all features in action:

```bash
python scripts/demo_models.py
```

## Related Modules

- `dataset.py`: PyTorch Dataset for loading emotion data
- `train.py`: Training script (to be implemented)
- `evaluate.py`: Evaluation script (to be implemented)

## References

- Requirements: 5.1, 5.2 (Emotion Classification Model)
- Design: Section 4 (Emotion Classification Model)
