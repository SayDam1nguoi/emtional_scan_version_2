"""
Training script with custom class weights for emotion balancing.

This script extends the base train.py to support custom class weights
defined in config/custom_class_weights.yaml

Usage:
    python train_with_custom_weights.py --dataset data/processed/dataset.csv --epochs 50
"""

import argparse
import yaml
import torch
from pathlib import Path

# Import the main training function
import train


def load_custom_weights(config_path: str = 'config/custom_class_weights.yaml') -> torch.Tensor:
    """
    Load custom class weights from YAML config.
    
    Args:
        config_path: Path to YAML config file
    
    Returns:
        Tensor of class weights in order: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    weights_dict = config['class_weights']
    
    # Order must match EMOTION_LABELS in dataset.py
    emotion_order = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    weights = [weights_dict[emotion] for emotion in emotion_order]
    
    print("\n" + "=" * 70)
    print("📊 Custom Class Weights Loaded")
    print("=" * 70)
    for emotion, weight in zip(emotion_order, weights):
        change_pct = (weight - 1.0) * 100
        emoji = "🔺" if weight > 1.0 else "🔻" if weight < 1.0 else "➖"
        print(f"  {emoji} {emotion:10s}: {weight:.2f} ({change_pct:+.0f}%)")
    print("=" * 70)
    
    return torch.FloatTensor(weights)


def main():
    """Main training function with custom weights."""
    
    # Parse arguments (reuse train.py's argument parser)
    parser = argparse.ArgumentParser(
        description='Train emotion recognition model with custom class weights'
    )
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to dataset CSV file')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training (default: 32)')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers (default: 4)')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='efficientnet_b2',
                       choices=['efficientnet_b2', 'efficientnet_b3', 'resnet101', 'vit_b16'],
                       help='Model architecture (default: efficientnet_b2)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                       help='Weight decay (default: 1e-4)')
    parser.add_argument('--max-grad-norm', type=float, default=1.0,
                       help='Maximum gradient norm for clipping (default: 1.0)')
    
    # Device arguments
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use (default: auto)')
    parser.add_argument('--mixed-precision', action='store_true',
                       help='Use mixed precision training (FP16)')
    
    # Output arguments
    parser.add_argument('--output-dir', type=str, default='models/',
                       help='Directory to save models (default: models/)')
    parser.add_argument('--log-dir', type=str, default='runs/',
                       help='Directory for TensorBoard logs (default: runs/)')
    
    # Early stopping
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience (default: 10)')
    
    # Custom weights
    parser.add_argument('--weights-config', type=str, 
                       default='config/custom_class_weights.yaml',
                       help='Path to custom weights config (default: config/custom_class_weights.yaml)')
    
    args = parser.parse_args()
    
    # Load custom weights
    custom_weights = load_custom_weights(args.weights_config)
    
    # Add custom weights to args
    args.use_class_weights = True
    args.custom_weights = custom_weights
    
    print("\n🚀 Starting training with custom class weights...")
    print(f"   Model: {args.model}")
    print(f"   Dataset: {args.dataset}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Device: {args.device}")
    print(f"   Mixed precision: {args.mixed_precision}")
    print()
    
    # Call the main training function from train.py
    # We need to modify train.py to accept custom_weights parameter
    # For now, we'll use a workaround
    
    import sys
    sys.argv = [
        'train.py',
        '--dataset', args.dataset,
        '--model', args.model,
        '--epochs', str(args.epochs),
        '--batch-size', str(args.batch_size),
        '--lr', str(args.lr),
        '--device', args.device,
        '--output-dir', args.output_dir,
        '--log-dir', args.log_dir,
        '--patience', str(args.patience),
        '--use-class-weights'
    ]
    
    if args.mixed_precision:
        sys.argv.append('--mixed-precision')
    
    # Monkey patch the get_class_weights method to return our custom weights
    from src.training.dataset import EmotionDataset
    original_get_class_weights = EmotionDataset.get_class_weights
    
    def custom_get_class_weights(self):
        return custom_weights
    
    EmotionDataset.get_class_weights = custom_get_class_weights
    
    # Run training
    train.main()
    
    # Restore original method
    EmotionDataset.get_class_weights = original_get_class_weights
    
    print("\n" + "=" * 70)
    print("✅ Training completed with custom class weights!")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Check TensorBoard logs: tensorboard --logdir runs/")
    print("2. Test the model: python demo.py --model models/efficientnet_b2_best.pth")
    print("3. Compare with baseline model to see improvement")
    print()


if __name__ == '__main__':
    main()
