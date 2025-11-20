# Inference Module

Module for loading trained emotion recognition models and performing inference.

## Components

### ModelLoader

Main class for loading and managing trained PyTorch models.

**Features:**
- Automatic device detection (CUDA/CPU with fallback)
- Model validation and error handling
- Model caching for efficient reuse
- Support for single and batch predictions

**Example Usage:**

```python
from src.inference import ModelLoader

# Initialize loader (auto-detects CUDA/CPU)
loader = ModelLoader(device='auto')

# Load trained model
model = loader.load_model('models/efficientnet_b2_best.pth')

# Predict emotion from face image
import torch
face_tensor = torch.randn(3, 224, 224)  # Preprocessed face image
prediction = loader.predict(model, face_tensor)

print(f"Emotion: {prediction.emotion}")
print(f"Confidence: {prediction.confidence:.2%}")
print(f"Probabilities: {prediction.probabilities}")
```

### Dataclasses

#### FaceDetection

Represents face detection results.

**Attributes:**
- `bbox`: Tuple of (x, y, width, height)
- `confidence`: Detection confidence (0.0 to 1.0)
- `landmarks`: Optional numpy array of 5 facial landmarks (2 eyes, nose, 2 mouth corners)

**Example:**

```python
from src.inference import FaceDetection
import numpy as np

face = FaceDetection(
    bbox=(100, 100, 200, 200),
    confidence=0.95,
    landmarks=np.array([[120, 130], [180, 130], [150, 160], [130, 190], [170, 190]])
)
```

#### EmotionPrediction

Represents emotion prediction results.

**Attributes:**
- `emotion`: Predicted emotion label (one of 7 basic emotions)
- `confidence`: Prediction confidence (0.0 to 1.0)
- `probabilities`: Dictionary mapping all emotion labels to their probabilities

**Example:**

```python
from src.inference import EmotionPrediction

prediction = EmotionPrediction(
    emotion='Happy',
    confidence=0.87,
    probabilities={
        'Angry': 0.02,
        'Disgust': 0.01,
        'Fear': 0.03,
        'Happy': 0.87,
        'Sad': 0.02,
        'Surprise': 0.03,
        'Neutral': 0.02
    }
)
```

## Requirements Addressed

- **Requirement 9.1**: GPU acceleration with automatic detection
- **Requirement 9.2**: CPU fallback when GPU is not available

## API Reference

### ModelLoader

#### `__init__(device='auto')`

Initialize ModelLoader.

**Parameters:**
- `device` (str): Device to use ('cuda', 'cpu', or 'auto')

#### `load_model(model_path, model_class=None, strict=True)`

Load a trained PyTorch model from checkpoint.

**Parameters:**
- `model_path` (str|Path): Path to model checkpoint file
- `model_class` (type, optional): Model class to instantiate
- `strict` (bool): Whether to strictly enforce state dict keys

**Returns:**
- `nn.Module`: Loaded model in evaluation mode

**Raises:**
- `FileNotFoundError`: If model file doesn't exist
- `RuntimeError`: If model loading fails
- `ValueError`: If model validation fails

#### `predict(model, face_image)`

Predict emotion from a single face image.

**Parameters:**
- `model` (nn.Module): Loaded emotion recognition model
- `face_image` (torch.Tensor|np.ndarray): Preprocessed face image

**Returns:**
- `EmotionPrediction`: Prediction results

#### `predict_batch(model, face_images)`

Predict emotions for a batch of face images.

**Parameters:**
- `model` (nn.Module): Loaded emotion recognition model
- `face_images` (torch.Tensor|list): Batch of face images

**Returns:**
- `list[EmotionPrediction]`: List of prediction results

#### `clear_cache()`

Clear cached models from memory.

#### `get_device_info()`

Get information about the current device.

**Returns:**
- `dict`: Device information including type, CUDA availability, etc.

## Testing

Run the test script to verify functionality:

```bash
python test_inference_loader.py
```

This will test:
- Dataclass creation and validation
- Model loading from checkpoint
- Single and batch predictions
- Model caching
- Device detection

## Notes

- Models are automatically cached after first load for efficiency
- Input images should be preprocessed (normalized, resized to 224x224)
- The module supports 7 basic emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- GPU acceleration is used automatically when available, with graceful fallback to CPU
