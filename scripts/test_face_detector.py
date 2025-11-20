"""
Test script for FaceDetector module.

Tests the face detection functionality with various scenarios including:
- Basic face detection
- Multi-face detection
- Confidence threshold filtering
- Performance benchmarking
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from src.inference import FaceDetector


def test_initialization():
    """Test FaceDetector initialization."""
    print("=" * 70)
    print("Test 1: FaceDetector Initialization")
    print("=" * 70)
    
    try:
        # Test auto device detection
        detector = FaceDetector(device='auto')
        print("✓ Auto device detection successful")
        
        # Test custom parameters
        detector = FaceDetector(
            device='auto',
            confidence_threshold=0.95,
            max_faces=5,
            target_size=(320, 240)
        )
        print("✓ Custom parameters successful")
        
        # Verify configuration
        config = detector.get_config()
        assert config['confidence_threshold'] == 0.95
        assert config['max_faces'] == 5
        assert config['target_size'] == (320, 240)
        print("✓ Configuration verification successful")
        
        print("\n✅ Initialization tests passed!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ Initialization test failed: {e}\n")
        return False


def test_confidence_threshold():
    """Test confidence threshold setting."""
    print("=" * 70)
    print("Test 2: Confidence Threshold")
    print("=" * 70)
    
    try:
        detector = FaceDetector()
        
        # Test valid thresholds
        detector.set_confidence_threshold(0.8)
        assert detector.confidence_threshold == 0.8
        print("✓ Set threshold to 0.8")
        
        detector.set_confidence_threshold(0.95)
        assert detector.confidence_threshold == 0.95
        print("✓ Set threshold to 0.95")
        
        # Test invalid threshold
        try:
            detector.set_confidence_threshold(1.5)
            print("❌ Should have raised ValueError for invalid threshold")
            return False
        except ValueError:
            print("✓ Correctly rejected invalid threshold")
        
        print("\n✅ Confidence threshold tests passed!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ Confidence threshold test failed: {e}\n")
        return False


def test_dummy_frame_detection():
    """Test face detection on dummy frame."""
    print("=" * 70)
    print("Test 3: Dummy Frame Detection")
    print("=" * 70)
    
    try:
        detector = FaceDetector(device='auto', confidence_threshold=0.9)
        
        # Create dummy frame
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test detection (may not find faces in random noise)
        start_time = time.time()
        detections = detector.detect_faces(dummy_frame)
        elapsed_ms = (time.time() - start_time) * 1000
        
        print(f"✓ Detection completed in {elapsed_ms:.2f}ms")
        print(f"✓ Detected {len(detections)} faces (expected 0 for random noise)")
        
        # Verify performance requirement (< 50ms per frame)
        if elapsed_ms < 50:
            print(f"✓ Performance requirement met (<50ms)")
        else:
            print(f"⚠ Performance: {elapsed_ms:.2f}ms (target: <50ms)")
        
        print("\n✅ Dummy frame detection test passed!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ Dummy frame detection test failed: {e}\n")
        return False


def test_invalid_inputs():
    """Test error handling for invalid inputs."""
    print("=" * 70)
    print("Test 4: Invalid Input Handling")
    print("=" * 70)
    
    try:
        detector = FaceDetector()
        
        # Test None frame
        try:
            detector.detect_faces(None)
            print("❌ Should have raised ValueError for None frame")
            return False
        except ValueError:
            print("✓ Correctly rejected None frame")
        
        # Test empty frame
        try:
            empty_frame = np.array([])
            detector.detect_faces(empty_frame)
            print("❌ Should have raised ValueError for empty frame")
            return False
        except ValueError:
            print("✓ Correctly rejected empty frame")
        
        # Test wrong shape
        try:
            wrong_shape = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
            detector.detect_faces(wrong_shape)
            print("❌ Should have raised ValueError for wrong shape")
            return False
        except ValueError:
            print("✓ Correctly rejected wrong shape frame")
        
        print("\n✅ Invalid input handling tests passed!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ Invalid input handling test failed: {e}\n")
        return False


def test_face_detection_result():
    """Test FaceDetection result structure."""
    print("=" * 70)
    print("Test 5: FaceDetection Result Structure")
    print("=" * 70)
    
    try:
        from src.inference import FaceDetection
        
        # Create sample detection
        landmarks = np.array([
            [120, 130],  # Left eye
            [180, 130],  # Right eye
            [150, 160],  # Nose
            [130, 190],  # Left mouth corner
            [170, 190]   # Right mouth corner
        ])
        
        detection = FaceDetection(
            bbox=(100, 100, 200, 200),
            confidence=0.95,
            landmarks=landmarks
        )
        
        # Verify attributes
        assert detection.bbox == (100, 100, 200, 200)
        assert detection.confidence == 0.95
        assert detection.landmarks.shape == (5, 2)
        print("✓ FaceDetection structure correct")
        
        # Test validation
        try:
            invalid_det = FaceDetection(
                bbox=(100, 100, 200, 200),
                confidence=1.5,  # Invalid
                landmarks=None
            )
            print("❌ Should have raised ValueError for invalid confidence")
            return False
        except ValueError:
            print("✓ FaceDetection validation works")
        
        print("\n✅ FaceDetection result structure tests passed!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ FaceDetection result structure test failed: {e}\n")
        return False


def benchmark_performance():
    """Benchmark detection performance."""
    print("=" * 70)
    print("Test 6: Performance Benchmark")
    print("=" * 70)
    
    try:
        detector = FaceDetector(device='auto', confidence_threshold=0.9)
        
        # Test different frame sizes
        sizes = [
            (320, 240, "Small"),
            (640, 480, "Medium"),
            (1280, 720, "Large"),
            (1920, 1080, "HD")
        ]
        
        print("\nPerformance by frame size:")
        print("-" * 50)
        
        for width, height, label in sizes:
            frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
            
            # Warm-up
            detector.detect_faces(frame)
            
            # Benchmark
            times = []
            for _ in range(5):
                start = time.time()
                detector.detect_faces(frame)
                times.append((time.time() - start) * 1000)
            
            avg_time = np.mean(times)
            std_time = np.std(times)
            
            status = "✓" if avg_time < 50 else "⚠"
            print(f"{status} {label} ({width}x{height}): {avg_time:.2f}ms ± {std_time:.2f}ms")
        
        print("\n✅ Performance benchmark completed!\n")
        return True
        
    except Exception as e:
        print(f"\n❌ Performance benchmark failed: {e}\n")
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("FACE DETECTOR TEST SUITE")
    print("=" * 70 + "\n")
    
    tests = [
        ("Initialization", test_initialization),
        ("Confidence Threshold", test_confidence_threshold),
        ("Dummy Frame Detection", test_dummy_frame_detection),
        ("Invalid Input Handling", test_invalid_inputs),
        ("FaceDetection Result Structure", test_face_detection_result),
        ("Performance Benchmark", benchmark_performance),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ Test '{name}' crashed: {e}\n")
            results.append((name, False))
    
    # Summary
    print("=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {name}")
    
    print("-" * 70)
    print(f"Total: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    print("=" * 70 + "\n")
    
    return passed == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
