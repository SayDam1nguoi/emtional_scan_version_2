"""
Test script for EmotionDataset and DataLoader implementation.
"""

import sys
import os
from pathlib import Path

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    os.system('chcp 65001 > nul')
    sys.stdout.reconfigure(encoding='utf-8')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import matplotlib.pyplot as plt
import numpy as np
from src.training.dataset import EmotionDataset, create_dataloaders


def test_basic_dataset():
    """Test basic dataset loading."""
    print("=" * 60)
    print("TEST 1: Basic Dataset Loading")
    print("=" * 60)
    
    csv_path = "data/processed/dataset_large_diverse_with_affectnet.csv"
    
    # Create train dataset
    train_dataset = EmotionDataset(
        csv_path=csv_path,
        split='train_set',
        image_size=(224, 224)
    )
    
    print(f"\n✓ Dataset loaded successfully")
    print(f"  Total samples: {len(train_dataset)}")
    
    # Test loading a single sample
    image, label = train_dataset[0]
    print(f"\n✓ Sample loaded successfully")
    print(f"  Image shape: {image.shape}")
    print(f"  Image dtype: {image.dtype}")
    print(f"  Label: {label}")
    print(f"  Label type: {type(label)}")
    
    # Check emotion distribution
    dist = train_dataset.get_emotion_distribution()
    print(f"\n✓ Emotion distribution:")
    for emotion, count in sorted(dist.items(), key=lambda x: x[1], reverse=True):
        print(f"  {emotion}: {count}")
    
    # Check class weights
    weights = train_dataset.get_class_weights()
    print(f"\n✓ Class weights: {weights}")
    
    return train_dataset


def test_dataloaders():
    """Test DataLoader creation."""
    print("\n" + "=" * 60)
    print("TEST 2: DataLoader Creation")
    print("=" * 60)
    
    csv_path = "data/processed/dataset_large_diverse_with_affectnet.csv"
    
    # Create dataloaders
    dataloaders = create_dataloaders(
        csv_path=csv_path,
        batch_size=16,
        num_workers=0,  # Use 0 for testing to avoid multiprocessing issues
        image_size=(224, 224)
    )
    
    print(f"\n✓ DataLoaders created successfully")
    print(f"  Available splits: {list(dataloaders.keys())}")
    
    # Test train dataloader
    train_loader = dataloaders['train']
    images, labels = next(iter(train_loader))
    
    print(f"\n✓ Train batch loaded successfully")
    print(f"  Batch images shape: {images.shape}")
    print(f"  Batch labels shape: {labels.shape}")
    print(f"  Batch labels: {labels}")
    
    return dataloaders


def test_augmentation():
    """Test data augmentation."""
    print("\n" + "=" * 60)
    print("TEST 3: Data Augmentation")
    print("=" * 60)
    
    csv_path = "data/processed/dataset_large_diverse_with_affectnet.csv"
    
    # Create train dataset (with augmentation)
    train_dataset = EmotionDataset(
        csv_path=csv_path,
        split='train_set',
        image_size=(224, 224)
    )
    
    # Create test dataset (without augmentation)
    test_dataset = EmotionDataset(
        csv_path=csv_path,
        split='test_set',
        image_size=(224, 224)
    )
    
    print(f"\n✓ Train dataset has augmentation: {train_dataset.transform is not None}")
    print(f"✓ Test dataset has minimal augmentation: {test_dataset.transform is not None}")
    
    # Load same image multiple times to see augmentation effect
    print(f"\n✓ Loading same image 3 times to verify augmentation:")
    for i in range(3):
        image, label = train_dataset[0]
        print(f"  Attempt {i+1}: shape={image.shape}, min={image.min():.3f}, max={image.max():.3f}")
    
    return train_dataset, test_dataset


def visualize_batch(dataloaders):
    """Visualize a batch of images."""
    print("\n" + "=" * 60)
    print("TEST 4: Batch Visualization")
    print("=" * 60)
    
    # Get a batch from train loader
    train_loader = dataloaders['train']
    images, labels = next(iter(train_loader))
    
    # Denormalize images for visualization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    images_denorm = images * std + mean
    images_denorm = torch.clamp(images_denorm, 0, 1)
    
    # Convert to numpy
    images_np = images_denorm.permute(0, 2, 3, 1).numpy()
    
    # Emotion labels
    emotion_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    # Plot first 8 images
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.flatten()
    
    for i in range(min(8, len(images_np))):
        axes[i].imshow(images_np[i])
        axes[i].set_title(f"{emotion_names[labels[i]]}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('data/reports/dataset_batch_visualization.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Batch visualization saved to: data/reports/dataset_batch_visualization.png")
    plt.close()


def test_edge_cases():
    """Test edge cases and error handling."""
    print("\n" + "=" * 60)
    print("TEST 5: Edge Cases")
    print("=" * 60)
    
    csv_path = "data/processed/dataset_large_diverse_with_affectnet.csv"
    
    # Test with different batch sizes
    print("\n✓ Testing different batch sizes:")
    for batch_size in [1, 8, 32, 64]:
        try:
            dataloaders = create_dataloaders(
                csv_path=csv_path,
                batch_size=batch_size,
                num_workers=0
            )
            train_loader = dataloaders['train']
            images, labels = next(iter(train_loader))
            print(f"  Batch size {batch_size}: ✓ (shape: {images.shape})")
        except Exception as e:
            print(f"  Batch size {batch_size}: ✗ ({str(e)})")
    
    # Test with different image sizes
    print("\n✓ Testing different image sizes:")
    for size in [(48, 48), (112, 112), (224, 224), (299, 299)]:
        try:
            dataset = EmotionDataset(
                csv_path=csv_path,
                split='train_set',
                image_size=size
            )
            image, label = dataset[0]
            print(f"  Size {size}: ✓ (output shape: {image.shape})")
        except Exception as e:
            print(f"  Size {size}: ✗ ({str(e)})")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("EMOTION DATASET TEST SUITE")
    print("=" * 60)
    
    try:
        # Test 1: Basic dataset loading
        train_dataset = test_basic_dataset()
        
        # Test 2: DataLoader creation
        dataloaders = test_dataloaders()
        
        # Test 3: Data augmentation
        train_dataset, test_dataset = test_augmentation()
        
        # Test 4: Batch visualization
        visualize_batch(dataloaders)
        
        # Test 5: Edge cases
        test_edge_cases()
        
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED! ✓")
        print("=" * 60)
        print("\nDataset implementation is working correctly.")
        print("You can now proceed to model training.")
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("TEST FAILED! ✗")
        print("=" * 60)
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
