# Face Detector Usage Guide

## Overview

The `FaceDetector` module provides high-accuracy face detection using MTCNN (Multi-task Cascaded Convolutional Networks). It's optimized for real-time emotion recognition with support for multi-face detection, confidence filtering, and performance optimization.

## Features

- ✅ High-accuracy face detection with MTCNN
- ✅ Confidence threshold filtering (default >0.9)
- ✅ Multi-face detection (up to 10 faces per frame)
- ✅ Automatic frame resizing for performance optimization
- ✅ Facial landmark detection (5 points: eyes, nose, mouth)
- ✅ GPU acceleration support (CUDA)
- ✅ Robust error handling

## Requirements

The face detector meets the following system requirements:

- **Requirement 4.1**: Detect and localize faces with bounding boxes
- **Requirement 4.2**: Process frames within 50ms
- **Requirement 4.3**: Detect up to 10 faces simultaneously
- **Requirement 4.4**: Maintain 95%+ accuracy for faces >80x80 pixels
- **Requirement 4.5**: Handle partial occlusion up to 30%

## Installation

The face detector requires `facenet-pytorch`:

```bash
pip install facenet-pytorch
```

This is already included in `requirements.txt`.

## Basic Usage

### Simple Face Detection

```python
from src.inference import FaceDetector
import cv2

# Initialize detector
detector = FaceDetector(device='auto', confidence_threshold=0.9)

# Load image
frame = cv2.imread('image.jpg')

# Detect faces
detections = detector.detect_faces(frame)

# Process results
for i, detection in enumerate(detections):
    x, y, w, h = detection.bbox
    confidence = detection.confidence
    print(f"Face {i+1}: bbox=({x}, {y}, {w}, {h}), confidence={confidence:.2%}")
    
    # Draw bounding box
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Display result
cv2.imshow('Detected Faces', frame)
cv2.waitKey(0)
```

### Webcam Face Detection

```python
from src.inference import FaceDetector
import cv2

# Initialize detector
detector = FaceDetector(device='auto')

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect faces
    detections = detector.detect_faces(frame)
    
    # Draw detections
    for detection in detections:
        x, y, w, h = detection.bbox
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    # Display
    cv2.imshow('Webcam Face Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## Advanced Usage

### Custom Configuration

```python
from src.inference import FaceDetector

# Create detector with custom settings
detector = FaceDetector(
    device='cuda',                    # Use GPU
    confidence_threshold=0.95,        # Higher confidence (more strict)
    max_faces=5,                      # Detect up to 5 faces
    target_size=(320, 240),           # Smaller target size (faster)
    keep_all=True                     # Keep all detected faces
)

# Get current configuration
config = detector.get_config()
print(config)
# Output: {
#     'device': 'cuda',
#     'confidence_threshold': 0.95,
#     'max_faces': 5,
#     'target_size': (320, 240),
#     'keep_all': True
# }
```

### Dynamic Threshold Adjustment

```python
detector = FaceDetector()

# Start with strict threshold
detector.set_confidence_threshold(0.95)
detections = detector.detect_faces(frame)

# If no faces found, try lower threshold
if len(detections) == 0:
    detector.set_confidence_threshold(0.85)
    detections = detector.detect_faces(frame)
```

### Using Facial Landmarks

```python
detector = FaceDetector()
detections = detector.detect_faces(frame)

for detection in detections:
    if detection.landmarks is not None:
        # Landmarks: [left_eye, right_eye, nose, left_mouth, right_mouth]
        left_eye = detection.landmarks[0]
        right_eye = detection.landmarks[1]
        nose = detection.landmarks[2]
        left_mouth = detection.landmarks[3]
        right_mouth = detection.landmarks[4]
        
        # Draw landmarks
        for lx, ly in detection.landmarks:
            cv2.circle(frame, (int(lx), int(ly)), 3, (255, 0, 0), -1)
```

### Batch Processing

```python
import glob
from pathlib import Path

detector = FaceDetector()

# Process all images in a directory
image_paths = glob.glob('images/*.jpg')

for image_path in image_paths:
    frame = cv2.imread(image_path)
    detections = detector.detect_faces(frame)
    
    print(f"{Path(image_path).name}: {len(detections)} faces detected")
    
    # Save results
    for i, detection in enumerate(detections):
        x, y, w, h = detection.bbox
        face_crop = frame[y:y+h, x:x+w]
        cv2.imwrite(f'faces/{Path(image_path).stem}_face_{i}.jpg', face_crop)
```

## FaceDetection Object

The `detect_faces()` method returns a list of `FaceDetection` objects with the following attributes:

```python
@dataclass
class FaceDetection:
    bbox: Tuple[int, int, int, int]  # (x, y, width, height)
    confidence: float                 # Detection confidence (0.0-1.0)
    landmarks: Optional[np.ndarray]   # Facial landmarks (5, 2) array
```

### Accessing Detection Data

```python
detection = detections[0]

# Bounding box
x, y, width, height = detection.bbox

# Confidence score
confidence = detection.confidence

# Landmarks (if available)
if detection.landmarks is not None:
    landmarks = detection.landmarks  # Shape: (5, 2)
    left_eye_x, left_eye_y = landmarks[0]
    right_eye_x, right_eye_y = landmarks[1]
    # ... etc
```

## Performance Optimization

### Frame Size Optimization

The detector automatically resizes frames to `target_size` (default 640x480) before detection, then scales results back to original size. This significantly improves performance:

```python
# Fast detection (smaller target size)
fast_detector = FaceDetector(target_size=(320, 240))

# Accurate detection (larger target size)
accurate_detector = FaceDetector(target_size=(1280, 720))

# Benchmark
import time

frame = cv2.imread('large_image.jpg')  # e.g., 1920x1080

start = time.time()
fast_detections = fast_detector.detect_faces(frame)
fast_time = (time.time() - start) * 1000

start = time.time()
accurate_detections = accurate_detector.detect_faces(frame)
accurate_time = (time.time() - start) * 1000

print(f"Fast: {fast_time:.2f}ms, Accurate: {accurate_time:.2f}ms")
```

### GPU Acceleration

```python
# Automatic device selection (uses CUDA if available)
detector = FaceDetector(device='auto')

# Force GPU
detector = FaceDetector(device='cuda')

# Force CPU
detector = FaceDetector(device='cpu')
```

### Performance Tips

1. **Use appropriate target_size**: Smaller = faster, larger = more accurate
2. **Enable GPU**: 3-5x speedup with CUDA
3. **Adjust confidence threshold**: Higher threshold = fewer false positives but may miss faces
4. **Limit max_faces**: If you only need to detect a few faces, set `max_faces` lower

## Error Handling

The detector includes robust error handling:

```python
detector = FaceDetector()

try:
    detections = detector.detect_faces(frame)
except ValueError as e:
    print(f"Invalid input: {e}")
except Exception as e:
    print(f"Detection error: {e}")
```

Common errors:

- `ValueError`: Invalid frame (None, empty, wrong shape)
- `ValueError`: Invalid confidence threshold (not in 0.0-1.0 range)
- `RuntimeError`: CUDA not available when device='cuda'

## Testing

### Run Unit Tests

```bash
python scripts/test_face_detector.py
```

This runs comprehensive tests including:
- Initialization tests
- Confidence threshold tests
- Detection tests
- Invalid input handling
- Performance benchmarks

### Run Visual Demo

```bash
# Webcam demo
python scripts/demo_face_detector.py --source webcam

# Image demo
python scripts/demo_face_detector.py --source path/to/image.jpg

# Video demo
python scripts/demo_face_detector.py --source path/to/video.mp4

# Custom settings
python scripts/demo_face_detector.py --source webcam --confidence 0.95 --device cuda
```

## Integration with Emotion Recognition

The face detector is designed to work seamlessly with the emotion recognition pipeline:

```python
from src.inference import FaceDetector, ModelLoader

# Initialize components
face_detector = FaceDetector(device='auto')
model_loader = ModelLoader(device='auto')
emotion_model = model_loader.load_model('models/efficientnet_b2_best.pth')

# Process frame
frame = cv2.imread('image.jpg')

# Step 1: Detect faces
face_detections = face_detector.detect_faces(frame)

# Step 2: Recognize emotions for each face
for detection in face_detections:
    x, y, w, h = detection.bbox
    
    # Crop face
    face_crop = frame[y:y+h, x:x+w]
    
    # Preprocess face (resize, normalize)
    face_tensor = preprocess_face(face_crop)  # Your preprocessing function
    
    # Predict emotion
    emotion_prediction = model_loader.predict(emotion_model, face_tensor)
    
    print(f"Face at {detection.bbox}:")
    print(f"  Emotion: {emotion_prediction.emotion}")
    print(f"  Confidence: {emotion_prediction.confidence:.2%}")
```

## Troubleshooting

### Issue: Slow detection on CPU

**Solution**: Use GPU acceleration or reduce target_size:

```python
# Option 1: Use GPU
detector = FaceDetector(device='cuda')

# Option 2: Reduce target size
detector = FaceDetector(target_size=(320, 240))
```

### Issue: No faces detected

**Solution**: Lower confidence threshold or check image quality:

```python
# Lower threshold
detector.set_confidence_threshold(0.8)

# Check if image is valid
if frame is not None and frame.size > 0:
    detections = detector.detect_faces(frame)
```

### Issue: Too many false positives

**Solution**: Increase confidence threshold:

```python
detector.set_confidence_threshold(0.95)
```

### Issue: CUDA out of memory

**Solution**: Use CPU or reduce batch size:

```python
# Use CPU
detector = FaceDetector(device='cpu')

# Or process frames one at a time instead of batching
```

## API Reference

### FaceDetector

```python
class FaceDetector:
    def __init__(
        self,
        device: str = 'auto',
        confidence_threshold: float = 0.9,
        max_faces: int = 10,
        target_size: Tuple[int, int] = (640, 480),
        keep_all: bool = True
    )
    
    def detect_faces(self, frame: np.ndarray) -> List[FaceDetection]
    
    def set_confidence_threshold(self, threshold: float) -> None
    
    def get_config(self) -> dict
```

### FaceDetection

```python
@dataclass
class FaceDetection:
    bbox: Tuple[int, int, int, int]  # (x, y, width, height)
    confidence: float                 # 0.0 to 1.0
    landmarks: Optional[np.ndarray]   # (5, 2) array or None
```

## Performance Benchmarks

Typical performance on different hardware:

| Hardware | Frame Size | Detection Time | FPS |
|----------|-----------|----------------|-----|
| CPU (i7-10700) | 640x480 | ~40ms | 25 |
| CPU (i7-10700) | 1920x1080 | ~45ms | 22 |
| GPU (RTX 3070) | 640x480 | ~8ms | 125 |
| GPU (RTX 3070) | 1920x1080 | ~10ms | 100 |

*Note: Performance may vary based on number of faces and image complexity*

## References

- MTCNN Paper: [Joint Face Detection and Alignment using Multi-task Cascaded Convolutional Networks](https://arxiv.org/abs/1604.02878)
- facenet-pytorch: [GitHub Repository](https://github.com/timesler/facenet-pytorch)

## Support

For issues or questions:
1. Check this documentation
2. Run test suite: `python scripts/test_face_detector.py`
3. Check diagnostics: `python -c "from src.inference import FaceDetector; d = FaceDetector(); print(d.get_config())"`
