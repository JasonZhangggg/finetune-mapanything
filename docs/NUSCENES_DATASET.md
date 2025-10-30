# NuScenes Dataset for MapAnything

This guide explains how to use the NuScenes dataset for fine-tuning MapAnything.

## Dataset Overview

The NuScenes dataset provides:

- **6 synchronized cameras** (360° coverage around the vehicle)
- **Metric calibration** (camera intrinsics and extrinsics)
- **LiDAR point clouds** (optional depth supervision)
- **1000 scenes** with 20s each (trainval split)

Camera layout:

```
        CAM_FRONT (cam0 - reference)
CAM_FRONT_LEFT          CAM_FRONT_RIGHT
    CAM_BACK_LEFT    CAM_BACK    CAM_BACK_RIGHT
```

## Coordinate System

### NuScenes Convention

- **Ego vehicle frame**: x-forward, y-left, z-up (right-handed)
- **Camera frame**: x-right, y-down, z-forward (OpenCV convention)
- Calibration provides: **cam → ego** transforms

### MapAnything Convention

- **World frame**: First camera (CAM_FRONT) frame
- **Camera poses**: **cam_k → cam0** (OpenCV cam2world with world=cam0)
- All poses are **relative to CAM_FRONT**

### Transformation Pipeline

The dataset implements the following coordinate transforms (following VGGT convention):

```python
# For each camera k:
ego_to_cam_k = get_mat34_ego_to_cam(cam_k)  # ego → cam_k
ego_to_cam0 = get_mat34_ego_to_cam(cam0)     # ego → cam0 (reference)
cam0_to_ego = inv_extrinsic_34(ego_to_cam0) # cam0 → ego

# Compose to get cam0 → cam_k
cam0_to_cam_k = compose_34(ego_to_cam_k, cam0_to_ego)

# Invert to get cam_k → cam0 (what MapAnything expects)
cam_k_to_cam0 = inv_extrinsic_34(cam0_to_cam_k)
```

**Result**: All cameras are expressed relative to CAM_FRONT, with first camera having identity pose.

## Setup

### 1. Install NuScenes DevKit

```bash
pip install nuscenes-devkit
```

### 2. Download NuScenes Dataset

Download from [nuScenes website](https://www.nuscenes.org/nuscenes#download):

- **v1.0-trainval**: Full training set (700 scenes train, 150 val)
- **v1.0-mini**: Small subset for testing (10 scenes)
- **Map expansion**: For map visualization (optional)

Expected directory structure:

```
/fs/scratch/PAS2099/dataset/nuscenes/
├── maps/
├── v1.0-trainval/
│   ├── samples/
│   ├── sweeps/
│   ├── *.json
└── v1.0-mini/
    └── ...
```

### 3. Update Config

Edit `configs/dataset/nuscenes_wai.yaml`:

```yaml
dataset_location: /path/to/your/nuscenes
version: v1.0-trainval # or v1.0-mini
use_lidar_depth: true # Enable LiDAR denyupth supervision
```

## Training

### Quick Start

```bash
# Single GPU
python scripts/train.py --config configs/train_nuscenes.yaml

# Multi-GPU (4 GPUs)
torchrun --nproc_per_node=4 scripts/train.py --config configs/train_nuscenes.yaml
```

### With Pre-trained Checkpoint

```bash
python scripts/train.py \
    --config configs/train_nuscenes.yaml \
    checkpoint_path=path/to/pretrained_model.pth
```

### Adjust for Your GPU

The default config assumes sufficient GPU memory for 6 views. Adjust batch size:

```yaml
# In configs/train_nuscenes.yaml
train_params:
  batch_size: 1 # Reduce if OOM (6 cameras * 518x518 is memory intensive)
```

## Features

### LiDAR Depth Supervision

Enable with `use_lidar_depth: true` in config. The dataset:

1. Loads LiDAR point cloud from LIDAR_TOP
2. Transforms: LiDAR → ego → camera
3. Projects points to image plane using camera intrinsics
4. Creates sparse depth map (closest depth per pixel)

### Multi-View Training

All 6 cameras are processed simultaneously:

- Consistent global coordinate frame (CAM_FRONT)
- Metric scale supervision enabled
- Multi-view geometry constraints

### Data Augmentation

Configured in the dataset config:

- Horizontal flipping
- Color jittering
- Random cropping (aug_crop parameter)

## Testing the Dataset

Run the test script to verify setup:

```bash
python scripts/test_nuscenes_dataset.py
```

This will:

- Load the dataset
- Print sample information
- Verify coordinate transforms (first camera should be identity)
- Save visualization of 6 cameras

## Validation

### Check Coordinate Frames

```pythontra
from mapanything.datasets.wai.nuscenes import NuScenesWAI

dataset = NuScenesWAI(
    dataset_location='/path/to/nuscenes',
    version='v1.0-mini',
    split='val',
)

sample = dataset[0]

# First camera should be identity
pose0 = sample['views'][0]['camera_pose'].numpy()
assert np.allclose(pose0, np.eye(4), atol=1e-5)
print("✓ First camera is identity (cam0 → cam0)")

# All poses should be orthonormal rotations
for i, view in enumerate(sample['views']):
    R = view['camera_pose'][:3, :3].numpy()
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-5)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-5)
    print(f"✓ Camera {i} has valid rotation matrix")
```

### Verify LiDAR Projection

```python
sample = dataset[0]

for i, view in enumerate(sample['views']):
    if 'depthmap' in view:
        depth = view['depthmap'].numpy()
        valid_pixels = (depth > 0).sum()
        print(f"Camera {i}: {valid_pixels} valid depth pixels")
        print(f"  Depth range: [{depth[depth > 0].min():.2f}, {depth[depth > 0].max():.2f}] meters")
```

## Troubleshooting

### Issue: "NUSCENES_DIR must be specified"

**Solution**: Set `dataset_location` in your config file.

### Issue: Map files not found

**Solution**: The dataset tries to skip map loading if files are missing. If you need maps, download the map expansion pack and extract to the dataset root.

### Issue: OOM during training

**Solution**: Reduce `batch_size` or `max_views` in config. 6 high-resolution cameras require significant GPU memory.

### Issue: First camera pose is not identity

**Solution**: Check coordinate transform logic. The dataset should produce identity for `sample['views'][0]['camera_pose']`.

## Implementation Details

### Key Methods

- `get_mat34_ego_to_cam()`: Gets ego→cam transform from NuScenes calibration
- `compose_34()`: Composes two 3x4 extrinsic matrices
- `inv_extrinsic_34()`: Inverts a 3x4 extrinsic matrix
- `_project_lidar_to_camera()`: Projects LiDAR points to camera image

### Output Format

Each sample returns:

```python
{
    'views': [  # List of 6 views
        {
            'img': PIL.Image,              # RGB image
            'intrinsics': torch.Tensor,    # (3, 3) camera matrix
            'camera_pose': torch.Tensor,   # (4, 4) cam→cam0 transform
            'is_metric_scale': torch.Tensor,  # [True]
            'depthmap': torch.Tensor,      # (H, W) optional depth
        },
        ...
    ],
    'scene_id': str,      # Scene token
    'sample_token': str,  # Sample token
}
```

## Citation

If you use this dataset integration, please cite NuScenes:

```bibtex
@article{caesar2020nuscenes,
  title={nuScenes: A multimodal dataset for autonomous driving},
  author={Caesar, Holger and Bankiti, Varun and Lang, Alex H and Vora, Sourabh and Liong, Venice Erin and Xu, Qiang and Krishnan, Anush and Pan, Yu and Baldan, Giancarlo and Beijbom, Oscar},
  journal={CVPR},
  year={2020}
}
```

## References

- [NuScenes Dataset](https://www.nuscenes.org/)
- [NuScenes DevKit](https://github.com/nutonomy/nuscenes-devkit)
- [MapAnything Paper](https://arxiv.org/abs/...)
