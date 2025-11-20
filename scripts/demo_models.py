"""
Demo script for BaseEmotionModel.

Shows how to:
1. Create models with different backbones
2. Use pretrained weights
3. Freeze/unfreeze backbone for transfer learning
4. Perform forward pass
5. View model summary
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import torch
from training.models import (
    create_model,
    create_efficientnet_b2,
    create_efficientnet_b3,
    create_resnet101,
    create_vit_b16
)


def demo_basic_usage():
    """Demo basic model creation and usage."""
    print("=" * 70)
    print("Demo 1: Basic Model Creation")
    print("=" * 70)
    
    # Create model with default settings
    model = create_model('efficientnet_b2', pretrained=False)
    print(f"\n✓ Created {model.backbone_name} model")
    
    # View summary
    model.summary()
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 224, 224)
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.2f}, {output.max():.2f}]")
    
    # Get predictions
    probs = torch.softmax(output, dim=1)
    predictions = torch.argmax(probs, dim=1)
    
    print(f"\nPredictions: {predictions}")
    print(f"Emotion names: {[model.EMOTIONS[p] for p in predictions]}")


def demo_all_backbones():
    """Demo all supported backbones."""
    print("\n" + "=" * 70)
    print("Demo 2: All Supported Backbones")
    print("=" * 70)
    
    backbones = ['efficientnet_b2', 'efficientnet_b3', 'resnet101', 'vit_b16']
    
    print("\nBackbone Comparison:")
    print("-" * 70)
    print(f"{'Backbone':<20} {'Total Params':<15} {'Trainable':<15}")
    print("-" * 70)
    
    for backbone in backbones:
        model = create_model(backbone, pretrained=False)
        params = model.count_parameters()
        print(f"{backbone:<20} {params['total']:>13,}  {params['trainable']:>13,}")


def demo_transfer_learning():
    """Demo transfer learning with frozen backbone."""
    print("\n" + "=" * 70)
    print("Demo 3: Transfer Learning (Freeze/Unfreeze)")
    print("=" * 70)
    
    # Create model with frozen backbone
    print("\nCreating model with frozen backbone...")
    model = create_model('efficientnet_b2', pretrained=False, freeze_backbone=True)
    
    params_frozen = model.count_parameters()
    print(f"Frozen state:")
    print(f"  Total params:     {params_frozen['total']:,}")
    print(f"  Trainable params: {params_frozen['trainable']:,}")
    print(f"  Frozen params:    {params_frozen['frozen']:,}")
    
    # Unfreeze for fine-tuning
    print("\nUnfreezing backbone for fine-tuning...")
    model.unfreeze_backbone()
    
    params_unfrozen = model.count_parameters()
    print(f"Unfrozen state:")
    print(f"  Total params:     {params_unfrozen['total']:,}")
    print(f"  Trainable params: {params_unfrozen['trainable']:,}")
    print(f"  Frozen params:    {params_unfrozen['frozen']:,}")


def demo_convenience_functions():
    """Demo convenience functions for creating specific models."""
    print("\n" + "=" * 70)
    print("Demo 4: Convenience Functions")
    print("=" * 70)
    
    print("\nCreating models using convenience functions:")
    
    # EfficientNet-B2
    model1 = create_efficientnet_b2(pretrained=False)
    print(f"✓ create_efficientnet_b2() -> {model1.backbone_name}")
    
    # EfficientNet-B3
    model2 = create_efficientnet_b3(pretrained=False)
    print(f"✓ create_efficientnet_b3() -> {model2.backbone_name}")
    
    # ResNet-101
    model3 = create_resnet101(pretrained=False)
    print(f"✓ create_resnet101() -> {model3.backbone_name}")
    
    # Vision Transformer
    model4 = create_vit_b16(pretrained=False)
    print(f"✓ create_vit_b16() -> {model4.backbone_name}")


def demo_training_setup():
    """Demo typical training setup."""
    print("\n" + "=" * 70)
    print("Demo 5: Typical Training Setup")
    print("=" * 70)
    
    # Create model
    model = create_efficientnet_b2(pretrained=False, freeze_backbone=True)
    
    # Setup optimizer (only for trainable params)
    optimizer = torch.optim.Adam(model.get_trainable_params(), lr=0.001)
    
    # Setup loss function
    criterion = torch.nn.CrossEntropyLoss()
    
    print("\nTraining setup:")
    print(f"Model: {model.backbone_name}")
    print(f"Backbone frozen: {model.is_backbone_frozen()}")
    print(f"Trainable params: {model.count_parameters()['trainable']:,}")
    print(f"Optimizer: Adam (lr=0.001)")
    print(f"Loss function: CrossEntropyLoss")
    
    # Simulate one training step
    print("\nSimulating one training step...")
    
    # Create dummy batch
    images = torch.randn(8, 3, 224, 224)
    labels = torch.randint(0, 7, (8,))
    
    # Forward pass
    model.train()
    outputs = model(images)
    loss = criterion(outputs, labels)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"✓ Forward pass: {images.shape} -> {outputs.shape}")
    print(f"✓ Loss: {loss.item():.4f}")
    print(f"✓ Backward pass completed")


def demo_model_saving_loading():
    """Demo saving and loading models."""
    print("\n" + "=" * 70)
    print("Demo 6: Saving and Loading Models")
    print("=" * 70)
    
    # Create and save model
    print("\nCreating model...")
    model = create_efficientnet_b2(pretrained=False)
    
    # Save model
    save_path = 'temp_model.pth'
    print(f"Saving model to {save_path}...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'backbone': model.backbone_name,
        'num_classes': model.num_classes,
        'dropout_p': model.dropout_p
    }, save_path)
    print("✓ Model saved")
    
    # Load model
    print(f"\nLoading model from {save_path}...")
    checkpoint = torch.load(save_path)
    
    # Create new model with same architecture
    loaded_model = create_model(
        backbone=checkpoint['backbone'],
        pretrained=False,
        dropout_p=checkpoint['dropout_p'],
        num_classes=checkpoint['num_classes']
    )
    
    # Load weights
    loaded_model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ Model loaded")
    
    # Verify
    print("\nVerifying loaded model...")
    test_input = torch.randn(2, 3, 224, 224)
    
    with torch.no_grad():
        output1 = model(test_input)
        output2 = loaded_model(test_input)
    
    # Check if outputs are identical
    is_identical = torch.allclose(output1, output2)
    print(f"Outputs identical: {is_identical}")
    
    # Clean up
    import os
    os.remove(save_path)
    print(f"✓ Cleaned up {save_path}")


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("BaseEmotionModel Demo")
    print("=" * 70)
    
    # Run all demos
    demo_basic_usage()
    demo_all_backbones()
    demo_transfer_learning()
    demo_convenience_functions()
    demo_training_setup()
    demo_model_saving_loading()
    
    print("\n" + "=" * 70)
    print("All demos completed successfully! ✓")
    print("=" * 70)
