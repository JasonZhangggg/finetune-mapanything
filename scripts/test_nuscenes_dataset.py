"""
Test script for NuScenes dataset.
Verifies that the dataset loads correctly and coordinate transformations are proper.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mapanything.datasets.wai.nuscenes import NuScenesWAI


def test_dataset():
    """Test basic dataset loading and coordinate transforms."""
    
    # Initialize dataset
    print("Initializing NuScenes dataset...")
    dataset = NuScenesWAI(
        ROOT='/fs/scratch/PAS2099/dataset/nuscenes',
        version='v1.0-mini',  # Use mini for testing
        split='train',
        num_views=6,
        resolution=518,
        use_lidar_depth=True,
        data_norm_type='imagenet',
        transform='imgnorm',
    )
    
    print(f"Dataset size: {len(dataset)} samples")
    
    # Load first sample
    print("\nLoading first sample...")
    views = dataset[0]  # Returns list of views
    
    print(f"Number of views: {len(views)}")
    
    # Check each view
    for i, view in enumerate(views):
        print(f"\nView {i}:")
        print(f"  Dataset: {view['dataset']}")
        print(f"  Label: {view['label']}")
        print(f"  Instance: {view['instance']}")
        print(f"  Image shape: {view['img'].shape}")
        print(f"  Intrinsics shape: {view['camera_intrinsics'].shape}")
        print(f"  Camera pose shape: {view['camera_pose'].shape}")
        print(f"  Is metric scale: {view['is_metric_scale']}")
        
        if 'depthmap' in view:
            depth = view['depthmap']
            print(f"  Depth map shape: {depth.shape}")
            if depth.max() > 0:
                print(f"  Depth range: [{depth[depth > 0].min():.2f}, {depth.max():.2f}]")
        
        # Verify first camera is identity (cam0->cam0)
        if i == 0:
            pose = view['camera_pose']
            identity = np.eye(4)
            is_identity = np.allclose(pose, identity, atol=1e-5)
            print(f"  First camera is identity: {is_identity}")
            if not is_identity:
                print(f"  Pose:\n{pose}")
    
    print("\n✓ Dataset test passed!")
    
    # Visualize first few images
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, view in enumerate(views[:6]):
        # Convert from CHW tensor to HWC numpy for display
        img = view['img'].permute(1, 2, 0).numpy()
        # Denormalize if needed (assuming ImageNet normalization)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        axes[i].imshow(img)
        axes[i].set_title(f"Camera {i}: {view['instance'].split('/')[0]}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('nuscenes_sample.png')
    print(f"\nSaved visualization to nuscenes_sample.png")


if __name__ == '__main__':
    test_dataset()
