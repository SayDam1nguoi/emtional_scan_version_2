"""
Demo script for FaceDetector with visual output.

This script demonstrates face detection on images or webcam with visual feedback.
It shows bounding boxes, confidence scores, and facial landmarks.

Usage:
    # Test with webcam
    python scripts/demo_face_detector.py --source webcam
    
    # Test with image
    python scripts/demo_face_detector.py --source path/to/image.jpg
    
    # Test with video
    python scripts/demo_face_detector.py --source path/to/video.mp4
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from src.inference import FaceDetector


def draw_face_detection(frame, detection):
    """
    Draw face detection results on frame.
    
    Args:
        frame: Input frame
        detection: FaceDetection object
    
    Returns:
        Frame with drawn detection
    """
    x, y, w, h = detection.bbox
    confidence = detection.confidence
    
    # Draw bounding box
    color = (0, 255, 0)  # Green
    thickness = 2
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
    
    # Draw confidence score
    label = f"Face: {confidence:.2%}"
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    
    # Draw label background
    cv2.rectangle(
        frame,
        (x, y - label_size[1] - 10),
        (x + label_size[0], y),
        color,
        -1
    )
    
    # Draw label text
    cv2.putText(
        frame,
        label,
        (x, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2
    )
    
    # Draw facial landmarks if available
    if detection.landmarks is not None:
        for i, (lx, ly) in enumerate(detection.landmarks):
            # Different colors for different landmarks
            if i < 2:  # Eyes
                landmark_color = (255, 0, 0)  # Blue
            elif i == 2:  # Nose
                landmark_color = (0, 255, 255)  # Yellow
            else:  # Mouth
                landmark_color = (255, 0, 255)  # Magenta
            
            cv2.circle(frame, (int(lx), int(ly)), 3, landmark_color, -1)
    
    return frame


def demo_image(image_path, detector):
    """
    Demo face detection on a single image.
    
    Args:
        image_path: Path to image file
        detector: FaceDetector instance
    """
    print(f"\nProcessing image: {image_path}")
    
    # Read image
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Error: Could not read image from {image_path}")
        return
    
    # Detect faces
    import time
    start_time = time.time()
    detections = detector.detect_faces(frame)
    elapsed_ms = (time.time() - start_time) * 1000
    
    print(f"Detected {len(detections)} faces in {elapsed_ms:.2f}ms")
    
    # Draw detections
    for i, detection in enumerate(detections):
        print(f"  Face {i+1}: bbox={detection.bbox}, confidence={detection.confidence:.4f}")
        frame = draw_face_detection(frame, detection)
    
    # Display result
    cv2.imshow('Face Detection Demo', frame)
    print("\nPress any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def demo_video(video_path, detector):
    """
    Demo face detection on a video file.
    
    Args:
        video_path: Path to video file
        detector: FaceDetector instance
    """
    print(f"\nProcessing video: {video_path}")
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video from {video_path}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video FPS: {fps:.2f}")
    print("\nPress 'q' to quit...")
    
    frame_count = 0
    total_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detect faces
        import time
        start_time = time.time()
        detections = detector.detect_faces(frame)
        elapsed_ms = (time.time() - start_time) * 1000
        total_time += elapsed_ms
        
        # Draw detections
        for detection in detections:
            frame = draw_face_detection(frame, detection)
        
        # Draw stats
        stats_text = f"Faces: {len(detections)} | Time: {elapsed_ms:.1f}ms | Frame: {frame_count}"
        cv2.putText(
            frame,
            stats_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        # Display
        cv2.imshow('Face Detection Demo', frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    avg_time = total_time / frame_count if frame_count > 0 else 0
    print(f"\nProcessed {frame_count} frames")
    print(f"Average detection time: {avg_time:.2f}ms per frame")


def demo_webcam(detector):
    """
    Demo face detection on webcam feed.
    
    Args:
        detector: FaceDetector instance
    """
    print("\nStarting webcam...")
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Webcam opened successfully")
    print("Press 'q' to quit...")
    
    frame_count = 0
    total_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from webcam")
            break
        
        frame_count += 1
        
        # Detect faces
        import time
        start_time = time.time()
        detections = detector.detect_faces(frame)
        elapsed_ms = (time.time() - start_time) * 1000
        total_time += elapsed_ms
        
        # Draw detections
        for detection in detections:
            frame = draw_face_detection(frame, detection)
        
        # Draw stats
        avg_time = total_time / frame_count
        fps = 1000 / avg_time if avg_time > 0 else 0
        stats_text = f"Faces: {len(detections)} | Time: {elapsed_ms:.1f}ms | FPS: {fps:.1f}"
        cv2.putText(
            frame,
            stats_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        # Display
        cv2.imshow('Face Detection Demo - Webcam', frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    avg_time = total_time / frame_count if frame_count > 0 else 0
    avg_fps = 1000 / avg_time if avg_time > 0 else 0
    print(f"\nProcessed {frame_count} frames")
    print(f"Average detection time: {avg_time:.2f}ms per frame")
    print(f"Average FPS: {avg_fps:.1f}")


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(
        description='Face Detection Demo',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Webcam demo
  python scripts/demo_face_detector.py --source webcam
  
  # Image demo
  python scripts/demo_face_detector.py --source path/to/image.jpg
  
  # Video demo
  python scripts/demo_face_detector.py --source path/to/video.mp4
  
  # Custom confidence threshold
  python scripts/demo_face_detector.py --source webcam --confidence 0.95
        """
    )
    
    parser.add_argument(
        '--source',
        type=str,
        default='webcam',
        help='Input source: "webcam", image path, or video path'
    )
    
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.9,
        help='Confidence threshold for face detection (0.0-1.0)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help='Device to run detection on'
    )
    
    parser.add_argument(
        '--max-faces',
        type=int,
        default=10,
        help='Maximum number of faces to detect'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("FACE DETECTOR DEMO")
    print("=" * 70)
    
    # Initialize detector
    print("\nInitializing FaceDetector...")
    detector = FaceDetector(
        device=args.device,
        confidence_threshold=args.confidence,
        max_faces=args.max_faces
    )
    
    # Run appropriate demo
    source = args.source.lower()
    
    if source == 'webcam':
        demo_webcam(detector)
    elif Path(source).exists():
        # Check if image or video
        ext = Path(source).suffix.lower()
        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            demo_image(source, detector)
        elif ext in ['.mp4', '.avi', '.mov', '.mkv']:
            demo_video(source, detector)
        else:
            print(f"Error: Unsupported file format: {ext}")
    else:
        print(f"Error: Source not found: {source}")
        print("Use 'webcam' for webcam or provide a valid file path")
    
    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)


if __name__ == '__main__':
    main()
