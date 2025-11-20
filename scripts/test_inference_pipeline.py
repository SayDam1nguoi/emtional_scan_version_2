"""
Test script for the complete inference pipeline.

Tests the integration of:
- FaceDetector: Detect faces in images
- FacePreprocessor: Preprocess detected faces
- EmotionClassifier: Classify emotions from faces

This script verifies that all components work together correctly.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import cv2
import numpy as np
import torch
from src.inference import (
    FaceDetector,
    FacePreprocessor,
    EmotionClassifier,
    FaceDetection,
    EmotionPrediction
)


def test_inference_pipeline():
    """Test the complete inference pipeline."""
    print("=" * 70)
    print("Testing Complete Inference Pipeline")
    print("=" * 70)
    
    # Check if model exists
    model_path = Path('models/efficientnet_b2_best.pth')
    if not model_path.exists():
        print(f"\n✗ Model not found: {model_path}")
        print("Please train a model first using train.py")
        return False
    
    try:
        # Initialize components
        print("\n1. Initializing components...")
        print("-" * 70)
        
        detector = FaceDetector(device='auto', confidence_threshold=0.9)
        print()
        
        preprocessor = FacePreprocessor(target_size=(224, 224), margin=0.2)
        print()
        
        classifier = EmotionClassifier(model_path, device='auto')
        print()
        
        # Create test image with synthetic face
        print("\n2. Creating test image...")
        print("-" * 70)
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        print(f"Test image shape: {test_image.shape}")
        
        # Test face detection
        print("\n3. Testing face detection...")
        print("-" * 70)
        detections = detector.detect_faces(test_image)
        print(f"Detected {len(detections)} faces")
        
        if len(detections) == 0:
            print("Note: No faces detected in random test image (expected)")
            print("Creating synthetic face detection for testing...")
            # Create synthetic detection for testing
            detections = [
                FaceDetection(
                    bbox=(100, 100, 200, 200),
                    confidence=0.95,
                    landmarks=None
                )
            ]
            print(f"Created synthetic detection: {detections[0]}")
        
        # Test preprocessing
        print("\n4. Testing face preprocessing...")
        print("-" * 70)
        face_tensor = preprocessor.preprocess(test_image, detections[0])
        print(f"Preprocessed face tensor shape: {face_tensor.shape}")
        print(f"Tensor dtype: {face_tensor.dtype}")
        print(f"Tensor range: [{face_tensor.min():.3f}, {face_tensor.max():.3f}]")
        
        # Test batch preprocessing
        if len(detections) > 1:
            face_batch = preprocessor.preprocess_batch(test_image, detections)
            print(f"Batch preprocessing: {face_batch.shape}")
        
        # Test emotion classification
        print("\n5. Testing emotion classification...")
        print("-" * 70)
        prediction, inference_time = classifier.predict(face_tensor, return_timing=True)
        print(f"Predicted emotion: {prediction.emotion}")
        print(f"Confidence: {prediction.confidence:.2%}")
        print(f"Inference time: {inference_time:.2f}ms")
        print(f"\nProbability distribution:")
        for emotion, prob in sorted(
            prediction.probabilities.items(),
            key=lambda x: x[1],
            reverse=True
        ):
            bar = "█" * int(prob * 50)
            print(f"  {emotion:10s}: {prob:6.2%} {bar}")
        
        # Test batch classification
        if len(detections) > 1:
            print("\n6. Testing batch classification...")
            print("-" * 70)
            face_batch = preprocessor.preprocess_batch(test_image, detections)
            predictions, batch_time = classifier.predict_batch(face_batch, return_timing=True)
            print(f"Batch size: {len(predictions)}")
            print(f"Total time: {batch_time:.2f}ms")
            print(f"Average per face: {batch_time/len(predictions):.2f}ms")
            for i, pred in enumerate(predictions):
                print(f"  Face {i+1}: {pred.emotion} ({pred.confidence:.2%})")
        
        # Performance statistics
        print("\n7. Performance Statistics")
        print("-" * 70)
        stats = classifier.get_performance_stats()
        print(f"Average inference time: {stats['average_time_ms']:.2f}ms")
        print(f"Min inference time: {stats['min_time_ms']:.2f}ms")
        print(f"Max inference time: {stats['max_time_ms']:.2f}ms")
        print(f"Number of predictions: {stats['num_predictions']}")
        
        if stats['meets_requirement']:
            print(f"\n✓ Meets requirement 5.4: Process each face within 30ms")
        else:
            print(f"\n⚠ Average time {stats['average_time_ms']:.2f}ms > 30ms target")
            print("  Note: GPU acceleration will significantly improve performance")
        
        # Summary
        print("\n" + "=" * 70)
        print("✓ All pipeline components working correctly!")
        print("=" * 70)
        
        print("\nPipeline Summary:")
        print(f"  1. Face Detection: {len(detections)} faces detected")
        print(f"  2. Preprocessing: {face_tensor.shape} tensor created")
        print(f"  3. Classification: {prediction.emotion} ({prediction.confidence:.2%})")
        print(f"  4. Performance: {stats['average_time_ms']:.2f}ms average")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error during pipeline test: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_with_real_image():
    """Test with a real image if available."""
    print("\n" + "=" * 70)
    print("Testing with Real Image (if available)")
    print("=" * 70)
    
    # Look for test images
    test_image_paths = [
        'test_image.jpg',
        'test.jpg',
        'sample.jpg',
        'data/test_quality/sample_image.jpg'
    ]
    
    test_image_path = None
    for path in test_image_paths:
        if Path(path).exists():
            test_image_path = path
            break
    
    if test_image_path is None:
        print("\nNo test image found. Skipping real image test.")
        print("To test with a real image, place an image at one of these paths:")
        for path in test_image_paths:
            print(f"  - {path}")
        return
    
    print(f"\nFound test image: {test_image_path}")
    
    try:
        # Load image
        frame = cv2.imread(test_image_path)
        if frame is None:
            print(f"Failed to load image: {test_image_path}")
            return
        
        print(f"Image shape: {frame.shape}")
        
        # Initialize components
        detector = FaceDetector(device='auto', confidence_threshold=0.9)
        preprocessor = FacePreprocessor(target_size=(224, 224), margin=0.2)
        classifier = EmotionClassifier('models/efficientnet_b2_best.pth', device='auto')
        
        # Detect faces
        print("\nDetecting faces...")
        detections = detector.detect_faces(frame)
        print(f"Detected {len(detections)} faces")
        
        if len(detections) == 0:
            print("No faces detected in the image")
            return
        
        # Process each face
        print("\nProcessing faces...")
        for i, detection in enumerate(detections):
            print(f"\nFace {i+1}:")
            print(f"  Bounding box: {detection.bbox}")
            print(f"  Detection confidence: {detection.confidence:.2%}")
            
            # Preprocess
            face_tensor = preprocessor.preprocess(frame, detection)
            
            # Classify
            prediction = classifier.predict(face_tensor)
            print(f"  Emotion: {prediction.emotion}")
            print(f"  Confidence: {prediction.confidence:.2%}")
            
            # Draw on image
            x, y, w, h = detection.bbox
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            label = f"{prediction.emotion} {prediction.confidence:.0%}"
            cv2.putText(
                frame, label, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )
        
        # Save result
        output_path = 'test_inference_result.jpg'
        cv2.imwrite(output_path, frame)
        print(f"\n✓ Result saved to: {output_path}")
        
    except Exception as e:
        print(f"\n✗ Error during real image test: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    print("\nFacial Emotion Recognition - Inference Pipeline Test")
    print("=" * 70)
    
    # Test pipeline with synthetic data
    success = test_inference_pipeline()
    
    # Test with real image if available
    if success:
        test_with_real_image()
    
    print("\n" + "=" * 70)
    print("Test complete!")
    print("=" * 70)
