# -*- coding: utf-8 -*-
"""
Video processors for emotion recognition.

Separate processors for camera (real-time) and video file (batch) processing
to optimize for different use cases.
"""

import cv2
import time
from typing import List, Tuple, Dict, Optional
from pathlib import Path

from .face_detector import FaceDetector
from .preprocessor import FacePreprocessor
from .emotion_classifier import EmotionClassifier
from .model_loader import FaceDetection, EmotionPrediction


class CameraProcessor:
    """
    Processor optimized for real-time camera input.
    
    Features:
    - Fast processing, skip frames if needed
    - Real-time display priority
    - Continuous processing
    """
    
    def __init__(
        self,
        detector: FaceDetector,
        preprocessor: FacePreprocessor,
        classifier: EmotionClassifier
    ):
        """
        Initialize camera processor.
        
        Args:
            detector: Face detector instance
            preprocessor: Face preprocessor instance
            classifier: Emotion classifier instance
        """
        self.detector = detector
        self.preprocessor = preprocessor
        self.classifier = classifier
        
        # Statistics
        self.emotion_counts = {}
        self.total_faces = 0
        self.frame_count = 0
        self.start_time = None
        
        # Initialize emotion counts
        if classifier.emotions:
            self.emotion_counts = {emotion: 0 for emotion in classifier.emotions}
    
    def reset_statistics(self):
        """Reset all statistics."""
        self.emotion_counts = {emotion: 0 for emotion in self.classifier.emotions}
        self.total_faces = 0
        self.frame_count = 0
        self.start_time = time.time()
    
    def process_frame(
        self,
        frame
    ) -> Tuple[List[Tuple[FaceDetection, EmotionPrediction]], float]:
        """
        Process a single frame from camera.
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            Tuple of (results, fps) where results is list of (detection, prediction)
        """
        if self.start_time is None:
            self.start_time = time.time()
        
        self.frame_count += 1
        
        # Detect faces
        detections = self.detector.detect_faces(frame)
        self.total_faces += len(detections)
        
        # Process each face
        results = []
        for detection in detections:
            try:
                # Preprocess
                face_tensor = self.preprocessor.preprocess(frame, detection)
                
                # Predict
                prediction = self.classifier.predict(face_tensor)
                
                # Update statistics
                if prediction.confidence >= self.classifier.confidence_threshold:
                    self.emotion_counts[prediction.emotion] += 1
                
                results.append((detection, prediction))
            except Exception as e:
                print(f"Error processing face: {e}")
                continue
        
        # Calculate FPS
        elapsed = time.time() - self.start_time
        fps = self.frame_count / elapsed if elapsed > 0 else 0
        
        return results, fps
    
    def get_statistics(self) -> Dict:
        """
        Get current statistics.
        
        Returns:
            Dictionary with statistics
        """
        elapsed = time.time() - self.start_time if self.start_time else 0
        
        return {
            'emotion_counts': self.emotion_counts.copy(),
            'total_faces': self.total_faces,
            'frame_count': self.frame_count,
            'elapsed_time': elapsed,
            'fps': self.frame_count / elapsed if elapsed > 0 else 0
        }


class VideoFileProcessor:
    """
    Processor optimized for video file input.
    
    Features:
    - Process every frame (no skipping)
    - Better accuracy with frame sampling
    - Temporal smoothing for consistent results
    - Detailed final report
    """
    
    def __init__(
        self,
        detector: FaceDetector,
        preprocessor: FacePreprocessor,
        classifier: EmotionClassifier,
        frame_skip: int = 0,
        temporal_window: int = 5
    ):
        """
        Initialize video file processor.
        
        Args:
            detector: Face detector instance
            preprocessor: Face preprocessor instance
            classifier: Emotion classifier instance
            frame_skip: Number of frames to skip (0 = process all frames)
            temporal_window: Number of frames for temporal smoothing
        """
        self.detector = detector
        self.preprocessor = preprocessor
        self.classifier = classifier
        self.frame_skip = frame_skip
        self.temporal_window = temporal_window
        
        # Statistics
        self.emotion_counts = {}
        self.total_faces = 0
        self.frame_count = 0
        self.processed_frames = 0
        self.start_time = None
        
        # Temporal smoothing
        self.face_history = {}  # Track faces across frames
        self.emotion_history = {}  # Store recent emotions for each face
        
        # Initialize emotion counts
        if classifier.emotions:
            self.emotion_counts = {emotion: 0 for emotion in classifier.emotions}
    
    def reset_statistics(self):
        """Reset all statistics."""
        self.emotion_counts = {emotion: 0 for emotion in self.classifier.emotions}
        self.total_faces = 0
        self.frame_count = 0
        self.processed_frames = 0
        self.start_time = time.time()
        self.face_history = {}
        self.emotion_history = {}
    
    def _should_process_frame(self) -> bool:
        """
        Determine if current frame should be processed.
        
        Returns:
            True if frame should be processed
        """
        if self.frame_skip == 0:
            return True
        return self.frame_count % (self.frame_skip + 1) == 0
    
    def _apply_temporal_smoothing(
        self,
        face_id: int,
        prediction: EmotionPrediction
    ) -> EmotionPrediction:
        """
        Apply temporal smoothing to prediction.
        
        Args:
            face_id: Unique face identifier
            prediction: Current prediction
        
        Returns:
            Smoothed prediction
        """
        # Initialize history for new face
        if face_id not in self.emotion_history:
            self.emotion_history[face_id] = []
        
        # Add current prediction
        self.emotion_history[face_id].append(prediction)
        
        # Keep only recent history
        if len(self.emotion_history[face_id]) > self.temporal_window:
            self.emotion_history[face_id].pop(0)
        
        # If not enough history, return current prediction
        if len(self.emotion_history[face_id]) < 3:
            return prediction
        
        # Average probabilities across temporal window
        avg_probs = {}
        for emotion in self.classifier.emotions:
            probs = [p.probabilities.get(emotion, 0) 
                    for p in self.emotion_history[face_id]]
            avg_probs[emotion] = sum(probs) / len(probs)
        
        # Find emotion with highest average probability
        smoothed_emotion = max(avg_probs.items(), key=lambda x: x[1])
        
        # Create smoothed prediction
        from .model_loader import EmotionPrediction
        return EmotionPrediction(
            emotion=smoothed_emotion[0],
            confidence=smoothed_emotion[1],
            probabilities=avg_probs
        )
    
    def process_frame(
        self,
        frame
    ) -> Tuple[List[Tuple[FaceDetection, EmotionPrediction]], float]:
        """
        Process a single frame from video file.
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            Tuple of (results, fps) where results is list of (detection, prediction)
        """
        if self.start_time is None:
            self.start_time = time.time()
        
        self.frame_count += 1
        
        # Check if we should process this frame
        if not self._should_process_frame():
            return [], 0
        
        self.processed_frames += 1
        
        # Detect faces - same as camera
        detections = self.detector.detect_faces(frame)
        self.total_faces += len(detections)
        
        # Process each face - same as camera
        results = []
        for idx, detection in enumerate(detections):
            try:
                # Preprocess
                face_tensor = self.preprocessor.preprocess(frame, detection)
                
                # Predict
                prediction = self.classifier.predict(face_tensor)
                
                # Update statistics directly (no smoothing for accuracy)
                if prediction.confidence >= self.classifier.confidence_threshold:
                    self.emotion_counts[prediction.emotion] += 1
                
                results.append((detection, prediction))
            except Exception as e:
                print(f"Error processing face: {e}")
                continue
        
        # Calculate FPS
        elapsed = time.time() - self.start_time
        fps = self.processed_frames / elapsed if elapsed > 0 else 0
        
        return results, fps
    
    def get_statistics(self) -> Dict:
        """
        Get current statistics.
        
        Returns:
            Dictionary with statistics
        """
        elapsed = time.time() - self.start_time if self.start_time else 0
        
        return {
            'emotion_counts': self.emotion_counts.copy(),
            'total_faces': self.total_faces,
            'frame_count': self.frame_count,
            'processed_frames': self.processed_frames,
            'elapsed_time': elapsed,
            'fps': self.processed_frames / elapsed if elapsed > 0 else 0,
            'processing_rate': self.processed_frames / self.frame_count if self.frame_count > 0 else 0
        }
    
    def get_dominant_emotion(self) -> Tuple[str, int, float]:
        """
        Get the dominant emotion from video analysis.
        
        Returns:
            Tuple of (emotion_name, count, percentage)
        """
        total = sum(self.emotion_counts.values())
        if total == 0:
            return ("Unknown", 0, 0.0)
        
        dominant = max(self.emotion_counts.items(), key=lambda x: x[1])
        percentage = (dominant[1] / total) * 100
        
        return (dominant[0], dominant[1], percentage)
