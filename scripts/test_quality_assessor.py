"""
Test script for ImageQualityAssessor

This script tests the quality assessment functionality on sample images.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data.quality_assessor import ImageQualityAssessor, assess_dataset_quality
import numpy as np
import cv2


def create_test_images(output_dir: Path):
    """Create synthetic test images with different quality issues"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Good quality image (bright, sharp, good resolution)
    good_img = np.random.randint(100, 150, (224, 224, 3), dtype=np.uint8)
    cv2.imwrite(str(output_dir / "good_quality.jpg"), good_img)
    
    # 2. Too dark image
    dark_img = np.random.randint(0, 30, (224, 224, 3), dtype=np.uint8)
    cv2.imwrite(str(output_dir / "too_dark.jpg"), dark_img)
    
    # 3. Too bright image
    bright_img = np.random.randint(225, 255, (224, 224, 3), dtype=np.uint8)
    cv2.imwrite(str(output_dir / "too_bright.jpg"), bright_img)
    
    # 4. Blurry image (apply Gaussian blur)
    blurry_img = np.random.randint(100, 150, (224, 224, 3), dtype=np.uint8)
    blurry_img = cv2.GaussianBlur(blurry_img, (15, 15), 0)
    cv2.imwrite(str(output_dir / "blurry.jpg"), blurry_img)
    
    # 5. Low resolution image
    low_res_img = np.random.randint(100, 150, (32, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(output_dir / "low_resolution.jpg"), low_res_img)
    
    print(f"Created 5 test images in {output_dir}")
    
    return [
        str(output_dir / "good_quality.jpg"),
        str(output_dir / "too_dark.jpg"),
        str(output_dir / "too_bright.jpg"),
        str(output_dir / "blurry.jpg"),
        str(output_dir / "low_resolution.jpg")
    ]


def test_single_image_assessment():
    """Test assessing a single image"""
    print("\n" + "="*60)
    print("TEST 1: Single Image Assessment")
    print("="*60)
    
    # Create test images
    test_dir = Path("data/test_quality")
    image_paths = create_test_images(test_dir)
    
    # Initialize assessor
    assessor = ImageQualityAssessor()
    
    # Assess each image
    for image_path in image_paths:
        print(f"\nAssessing: {Path(image_path).name}")
        metrics = assessor.assess_image(image_path)
        
        print(f"  Brightness: {metrics.brightness:.2f} "
              f"(too_dark={metrics.is_too_dark}, too_bright={metrics.is_too_bright})")
        print(f"  Blur Score: {metrics.blur_score:.2f} (blurry={metrics.is_blurry})")
        print(f"  Face Confidence: {metrics.face_confidence:.2f}")
        print(f"  Resolution: {metrics.resolution} (low_res={metrics.is_low_resolution})")
        print(f"  Overall Quality: {metrics.overall_quality}")
    
    print("\n✓ Single image assessment test completed")


def test_batch_assessment():
    """Test batch assessment with multiprocessing"""
    print("\n" + "="*60)
    print("TEST 2: Batch Assessment")
    print("="*60)
    
    # Create test images
    test_dir = Path("data/test_quality")
    image_paths = create_test_images(test_dir)
    
    # Assess batch
    output_csv = "data/test_quality/quality_metrics.csv"
    metrics_list, report = assess_dataset_quality(
        image_paths=image_paths,
        output_csv=output_csv,
        n_workers=2  # Use 2 workers for testing
    )
    
    print(f"\n✓ Batch assessment completed")
    print(f"  Total images: {len(metrics_list)}")
    print(f"  CSV saved to: {output_csv}")
    
    # Print report
    print("\nQuality Report:")
    print(f"  Good: {report['quality_distribution']['good']} "
          f"({report['quality_distribution']['good_percentage']:.1f}%)")
    print(f"  Acceptable: {report['quality_distribution']['acceptable']} "
          f"({report['quality_distribution']['acceptable_percentage']:.1f}%)")
    print(f"  Poor: {report['quality_distribution']['poor']} "
          f"({report['quality_distribution']['poor_percentage']:.1f}%)")
    
    print("\nIssue Counts:")
    for issue, count in report['issue_counts'].items():
        percentage = report['issue_percentages'][issue]
        print(f"  {issue}: {count} ({percentage:.1f}%)")
    
    print("\nAverage Metrics:")
    for metric, value in report['average_metrics'].items():
        print(f"  {metric}: {value:.2f}")


def test_filtering():
    """Test filtering low quality images"""
    print("\n" + "="*60)
    print("TEST 3: Quality Filtering")
    print("="*60)
    
    # Create test images
    test_dir = Path("data/test_quality")
    image_paths = create_test_images(test_dir)
    
    # Initialize assessor and assess
    assessor = ImageQualityAssessor()
    metrics_list = [assessor.assess_image(path) for path in image_paths]
    
    # Filter out poor quality
    good_images = assessor.filter_low_quality(
        metrics_list,
        remove_poor=True,
        remove_acceptable=False
    )
    
    print(f"\nOriginal images: {len(image_paths)}")
    print(f"After filtering (remove poor): {len(good_images)}")
    print("\nRemaining images:")
    for img_path in good_images:
        print(f"  - {Path(img_path).name}")
    
    print("\n✓ Filtering test completed")


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("IMAGE QUALITY ASSESSOR TEST SUITE")
    print("="*60)
    
    try:
        test_single_image_assessment()
        test_batch_assessment()
        test_filtering()
        
        print("\n" + "="*60)
        print("ALL TESTS PASSED ✓")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
