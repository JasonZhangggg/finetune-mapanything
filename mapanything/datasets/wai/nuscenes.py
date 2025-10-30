"""
NuScenes dataset for MapAnything training.
Supports multi-view camera images with GT poses, intrinsics, and optional LiDAR depth.
"""

import os
import numpy as np
from PIL import Image
from PIL.Image import Resampling
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points
import torch

from mapanything.datasets.base.base_dataset import BaseDataset
from mapanything.utils.hf_utils.hf_helpers import initialize_mapanything_local
from mapanything.models import MapAnything
from mapanything.utils.image import preprocess_inputs

class NuScenesWAI(BaseDataset):
    """
    NuScenes dataset containing urban driving scenes with 6 synchronized cameras.
    """
    
    def __init__(
        self,
        *args,
        ROOT=None,
        dataset_metadata_dir=None,
        split='train',
        version='v1.0-trainval',
        use_lidar_depth=True,
        use_dense_depth_from_model: bool = False,
        dense_depth_cache_dir: str | None = None,
        overfit_num_sets=None,
        sample_specific_scene=False,
        specific_scene_name=None,
        **kwargs
    ):
        """
        Initialize the dataset attributes.
        
        Args:
            ROOT: Root directory of the NuScenes dataset.
            dataset_metadata_dir: Not used for NuScenes (kept for consistency with other datasets).
            split: Dataset split ('train' or 'val').
            version: NuScenes version ('v1.0-trainval', 'v1.0-mini', etc.)
            use_lidar_depth: Whether to project LiDAR to images for depth GT.
            overfit_num_sets: If None, use all samples. Else, truncate to this number.
            sample_specific_scene: Whether to sample a specific scene from the dataset.
            specific_scene_name: Name of the specific scene to sample.
        """
        # Initialize the dataset attributes
        super().__init__(*args, **kwargs)
        
        if ROOT is None:
            raise ValueError("ROOT must be specified for NuScenes dataset")
        
        self.ROOT = ROOT
        self.dataset_metadata_dir = dataset_metadata_dir
        self.split = split
        self.version = version
        self.use_lidar_depth = use_lidar_depth
        self.use_dense_depth_from_model = bool(use_dense_depth_from_model)

        # Cache for dense depths
        self.dense_depth_cache_dir = (
            dense_depth_cache_dir
            if dense_depth_cache_dir is not None
            else os.path.join(self.ROOT, "dense_depth_cache", self.version, self.split)
        )
        os.makedirs(self.dense_depth_cache_dir, exist_ok=True)
        self.overfit_num_sets = overfit_num_sets
        self.sample_specific_scene = sample_specific_scene
        self.specific_scene_name = specific_scene_name
        
        print(f"Loading NuScenes {version} - {split}...")
        self.nusc = NuScenes(version=version, dataroot=self.ROOT, verbose=False)
        
        # Define the dataset type flags
        self.is_metric_scale = True  # NuScenes has metric poses and depth
        self.is_synthetic = False
        
        # Camera types in NuScenes (6 cameras) - CAM_FRONT is reference (cam0)
        self.camera_types = [
            'CAM_FRONT',        # Reference camera (cam0)
            'CAM_FRONT_LEFT',
            'CAM_FRONT_RIGHT',
            'CAM_BACK',
            'CAM_BACK_LEFT',
            'CAM_BACK_RIGHT',
        ]
        
        # Initialize NuScenes
        self._load_data()

        # Precompute dense depths if requested, then free the teacher to release memory
        if self.use_dense_depth_from_model:
            self._precompute_dense_depths_and_cleanup()
    
    def _load_data(self):
        """Load the NuScenes data and build scene list."""
        # Use official NuScenes split
        try:
            from nuscenes.utils.splits import create_splits_scenes
            splits = create_splits_scenes()
            if self.split == 'train':
                split_scenes = splits['train']
            else:  # val
                split_scenes = splits['val']
        except:
            # Fallback: simple 80/20 split
            all_scenes = [s['name'] for s in self.nusc.scene]
            n_train = int(0.8 * len(all_scenes))
            if self.split == 'train':
                split_scenes = all_scenes[:n_train]
            else:
                split_scenes = all_scenes[n_train:]
        
        # Get the list of all scenes
        if not self.sample_specific_scene:
            self.scenes = []
            # Collect all samples from split scenes
            for scene in self.nusc.scene:
                if scene['name'] not in split_scenes:
                    continue
                
                # Iterate through all samples in this scene
                sample_token = scene['first_sample_token']
                while sample_token != '':
                    sample = self.nusc.get('sample', sample_token)
                    self.scenes.append(sample)
                    sample_token = sample['next']
                    
            # Apply overfit truncation if specified
            if self.overfit_num_sets is not None:
                self.scenes = self.scenes[:self.overfit_num_sets]
        else:
            # Find the specific scene
            self.scenes = []
            for scene in self.nusc.scene:
                if scene['name'] == self.specific_scene_name:
                    sample_token = scene['first_sample_token']
                    while sample_token != '':
                        sample = self.nusc.get('sample', sample_token)
                        self.scenes.append(sample)
                        sample_token = sample['next']
                    break
        
        self.num_of_scenes = len(self.scenes)
        print(f"NuScenes {self.split}: {self.num_of_scenes} samples")
    
    # Helper methods for coordinate transformations (following VGGT convention)
    def mat34_to_Rt(self, E):
        """Extract rotation and translation from 3x4 matrix."""
        return E[:, :3], E[:, 3]
    
    def get_mat34_ego_to_cam(self, calibrated_sensor_token):
        """
        Get ego->cam extrinsic matrix (3x4).
        NuScenes stores cam->ego, so we invert it.
        """
        calib = self.nusc.get('calibrated_sensor', calibrated_sensor_token)
        R_cam_ego = Quaternion(calib['rotation']).rotation_matrix  # cam->ego rotation
        t_cam_ego = np.array(calib['translation'], dtype=np.float64)  # cam->ego translation
        
        # Invert to get ego->cam
        E = np.zeros((3, 4), dtype=np.float64)
        E[:, :3] = R_cam_ego.T  # R_ego_cam
        E[:, 3] = -R_cam_ego.T @ t_cam_ego  # -R_ego_cam @ t_cam_ego
        return E
    
    def inv_extrinsic_34(self, E):
        """Invert a 3x4 extrinsic matrix."""
        R, t = self.mat34_to_Rt(E)
        Ei = np.zeros((3, 4), dtype=np.float64)
        Ei[:, :3] = R.T
        Ei[:, 3] = -R.T @ t
        return Ei
    
    def compose_34(self, A, B):
        """Compose two 3x4 extrinsic matrices: C = A @ B."""
        RA, tA = self.mat34_to_Rt(A)
        RB, tB = self.mat34_to_Rt(B)
        RC = RA @ RB
        tC = RA @ tB + tA
        C = np.zeros((3, 4), dtype=np.float64)
        C[:, :3] = RC
        C[:, 3] = tC
        return C
    
    def extrinsic34_to_44(self, E):
        """Convert 3x4 to 4x4 homogeneous matrix."""
        E_4x4 = np.eye(4, dtype=E.dtype)
        E_4x4[:3, :] = E
        return E_4x4

    def _dense_cache_path(self, scene_token: str, cam_token: str) -> str:
        return os.path.join(self.dense_depth_cache_dir, f"{scene_token}_{cam_token}.npy")

    @torch.no_grad()
    def _precompute_dense_depths_and_cleanup(self):
        print(f"[NuScenesWAI] Precomputing dense depths into {self.dense_depth_cache_dir} ...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = MapAnything.from_pretrained("facebook/map-anything").to(device)
        model = model.eval()

        for sample in self.scenes:
            # Build cam0 world
            cam0_token = sample['data'][self.camera_types[0]]
            cam0_sd = self.nusc.get('sample_data', cam0_token)
            ego_to_cam0 = self.get_mat34_ego_to_cam(cam0_sd['calibrated_sensor_token'])
            cam0_to_ego = self.inv_extrinsic_34(ego_to_cam0)

            batch_views = []
            out_keys = []
            for cam_type in self.camera_types:
                cam_token = sample['data'][cam_type]
                cam_sd = self.nusc.get('sample_data', cam_token)
                cache_path = self._dense_cache_path(sample['scene_token'], cam_sd['token'])
                if os.path.exists(cache_path):
                    continue

                img_path = os.path.join(self.nusc.dataroot, cam_sd['filename'])
                img = np.array(Image.open(img_path).convert('RGB'))
                calib = self.nusc.get('calibrated_sensor', cam_sd['calibrated_sensor_token'])
                K = np.array(calib['camera_intrinsic'], dtype=np.float32)
                ego_to_cam = self.get_mat34_ego_to_cam(cam_sd['calibrated_sensor_token'])
                cam0_to_cam = self.compose_34(ego_to_cam, cam0_to_ego)
                cam_to_cam0 = self.inv_extrinsic_34(cam0_to_cam)
                c2w = self.extrinsic34_to_44(cam_to_cam0).astype(np.float32)

                sparse_depth = self._project_lidar_to_camera(sample, cam_sd) if self.use_lidar_depth else np.full((img.shape[0], img.shape[1]), 0.0, dtype=np.float32)

                img_in, depth_in, K_in = img, sparse_depth, K

                batch_views.append({
                    'img': img_in,
                    'intrinsics': torch.tensor(K_in, dtype=torch.float32),
                    'camera_poses': torch.tensor(c2w, dtype=torch.float32),
                    'depth_z': torch.tensor(depth_in, dtype=torch.float32),
                    'is_metric_scale': torch.tensor([True], dtype=torch.bool),
                })
                out_keys.append((sample['scene_token'], cam_sd['token']))

            if not batch_views:
                continue
            processed_views = preprocess_inputs(batch_views)

            outs = model.infer(processed_views, memory_efficient_inference=False, use_amp=False, apply_mask=False, mask_edges=False, apply_confidence_mask=False)
            for (scene_tok, cam_tok), out in zip(out_keys, outs):
                d = out['depth_z'][0].squeeze(-1).detach().cpu().numpy().astype(np.float32)
                np.save(self._dense_cache_path(scene_tok, cam_tok), d)

        # Free resources
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def _project_lidar_to_camera(self, sample, cam_sd):
        """
        Project LiDAR points to camera image and create depth map.
        
        Args:
            sample: NuScenes sample dict
            cam_sd: Camera sample_data dict
            
        Returns:
            depth_map: (H, W) numpy array with depth values in meters
        """
        # Get LiDAR data (LIDAR_TOP)
        lidar_token = sample['data']['LIDAR_TOP']
        lidar_sd = self.nusc.get('sample_data', lidar_token)

        # Load LiDAR point cloud
        lidar_path = os.path.join(self.nusc.dataroot, lidar_sd['filename'])
        pc = LidarPointCloud.from_file(lidar_path)

        # Calibrations (sensor <-> ego)
        cam_calib = self.nusc.get('calibrated_sensor', cam_sd['calibrated_sensor_token'])
        lidar_calib = self.nusc.get('calibrated_sensor', lidar_sd['calibrated_sensor_token'])
        cam_intrinsic = np.array(cam_calib['camera_intrinsic'], dtype=np.float32)

        # Ego poses (ego -> global) at respective timestamps
        cam_ego_pose = self.nusc.get('ego_pose', cam_sd['ego_pose_token'])
        lidar_ego_pose = self.nusc.get('ego_pose', lidar_sd['ego_pose_token'])

        # Build transforms as incremental rotations/translations applied to pc in-place
        # 1) LiDAR sensor -> Ego (lidar timestamp)
        pc.rotate(Quaternion(lidar_calib['rotation']).rotation_matrix)
        pc.translate(np.array(lidar_calib['translation'], dtype=np.float64))

        # 2) Ego (lidar) -> Global
        pc.rotate(Quaternion(lidar_ego_pose['rotation']).rotation_matrix)
        pc.translate(np.array(lidar_ego_pose['translation'], dtype=np.float64))

        # 3) Global -> Ego (camera) [inverse of ego(cam)->global]
        R_ego_cam_global = Quaternion(cam_ego_pose['rotation']).rotation_matrix
        t_ego_cam_global = np.array(cam_ego_pose['translation'], dtype=np.float64)
        R_global_to_ego_cam = R_ego_cam_global.T
        t_global_to_ego_cam = -R_global_to_ego_cam @ t_ego_cam_global
        pc.rotate(R_global_to_ego_cam)
        pc.translate(t_global_to_ego_cam)

        # 4) Ego (camera) -> Camera [inverse of sensor->ego]
        R_cam_ego = Quaternion(cam_calib['rotation']).rotation_matrix
        t_cam_ego = np.array(cam_calib['translation'], dtype=np.float64)
        R_ego_to_cam = R_cam_ego.T
        t_ego_to_cam = -R_ego_to_cam @ t_cam_ego
        pc.rotate(R_ego_to_cam)
        pc.translate(t_ego_to_cam)

        # Points now in camera frame
        points = pc.points[:3, :]

        # Keep points in front of camera
        depths = points[2, :]
        valid = depths > 0
        points = points[:, valid]
        depths = depths[valid]

        # Project to image plane
        points_img = view_points(points, cam_intrinsic, normalize=True)

        # Use actual image dimensions from sample_data
        img_width = cam_sd.get('width', None)
        img_height = cam_sd.get('height', None)
        if img_width is None or img_height is None:
            # Fallback: read image to get size
            img_path = os.path.join(self.nusc.dataroot, cam_sd['filename'])
            with Image.open(img_path) as _im:
                img_width, img_height = _im.size

        # Filter points within image bounds
        u = points_img[0, :]
        v = points_img[1, :]
        in_bounds = (u >= 0) & (u < img_width) & (v >= 0) & (v < img_height)
        u = u[in_bounds]
        v = v[in_bounds]
        depths = depths[in_bounds]

        # Rasterize depth with z-buffer (nearest depth wins)
        depth_map = np.zeros((int(img_height), int(img_width)), dtype=np.float32)
        u_int = np.round(u).astype(np.int32)
        v_int = np.round(v).astype(np.int32)
        for uu, vv, d in zip(u_int, v_int, depths):
            # Bounds check (paranoia)
            if 0 <= uu < img_width and 0 <= vv < img_height:
                if depth_map[vv, uu] == 0 or d < depth_map[vv, uu]:
                    depth_map[vv, uu] = float(d)

        return depth_map
    
    def _get_views(self, sampled_idx, num_views_to_sample, resolution):
        """
        Get views for a given sample index.
        
        Args:
            sampled_idx: Index of the sample to load
            num_views_to_sample: Number of views to sample (will use all 6 cameras)
            resolution: Target resolution as (width, height)
            
        Returns:
            List of view dictionaries
        """
        # Get the sample
        sample = self.scenes[sampled_idx]
        
        # First, get reference camera (CAM_FRONT = cam0) for coordinate frame
        cam0_token = sample['data'][self.camera_types[0]]  # CAM_FRONT
        cam0_sd = self.nusc.get('sample_data', cam0_token)
        
        # Get ego->cam0 transform
        ego_to_cam0 = self.get_mat34_ego_to_cam(cam0_sd['calibrated_sensor_token'])
        cam0_to_ego = self.inv_extrinsic_34(ego_to_cam0)  # cam0->ego
        
        # Collect data from all cameras (up to num_views_to_sample)
        views = []
        num_cameras = min(num_views_to_sample, len(self.camera_types))
        
        for cam_idx, cam_type in enumerate(self.camera_types[:num_cameras]):
            # Get sample_data for this camera
            cam_token = sample['data'][cam_type]
            cam_sd = self.nusc.get('sample_data', cam_token)
            
            # Load image
            img_path = os.path.join(self.nusc.dataroot, cam_sd['filename'])
            image = Image.open(img_path).convert('RGB')
            image = np.array(image)  # Convert to numpy for processing
            
            # Get calibration
            calib = self.nusc.get('calibrated_sensor', cam_sd['calibrated_sensor_token'])
            
            # Intrinsics (3x3)
            intrinsics = np.array(calib['camera_intrinsic'], dtype=np.float32)
            
            # Extrinsics: Convert from ego-relative to cam0-relative
            # Following VGGT convention: cam_k -> ego -> cam0
            ego_to_cam = self.get_mat34_ego_to_cam(cam_sd['calibrated_sensor_token'])
            cam0_to_cam = self.compose_34(ego_to_cam, cam0_to_ego)  # (cam0 -> cam_k)
            
            # Invert to get cam_k -> cam0 (OpenCV cam2world with world=cam0)
            cam_to_cam0 = self.inv_extrinsic_34(cam0_to_cam)
            c2w_pose = self.extrinsic34_to_44(cam_to_cam0).astype(np.float32)
            
            # Load dense depth from cache if available, else fallback
            cache_path = self._dense_cache_path(sample['scene_token'], cam_sd['token']) if self.use_dense_depth_from_model else None
            if cache_path and os.path.exists(cache_path):
                depthmap = np.load(cache_path).astype(np.float32)
                # Ensure cached depth matches raw image HxW before joint crop/resize
                if depthmap.shape != (image.shape[0], image.shape[1]):
                    depthmap = np.array(
                        Image.fromarray(depthmap).resize(
                            (image.shape[1], image.shape[0]), resample=Resampling.BILINEAR
                        ),
                        dtype=np.float32,
                    )
            else:
                if self.use_lidar_depth:
                    depthmap = self._project_lidar_to_camera(sample, cam_sd)
                else:
                    depthmap = np.full((image.shape[0], image.shape[1]), 0.0, dtype=np.float32)
            
            # Get the non ambiguous mask (zero depth pixels are sky or ambiguous)
            non_ambiguous_mask = (depthmap > 0).astype(int)

            # Mask out the outlier depth (horizon depth)
            percentile_depth = np.percentile(depthmap, 95) 
            depthmap[depthmap > percentile_depth] = 0

            additional_quantities_to_resize = [non_ambiguous_mask]

            # Resize the data to match the desired resolution
            image, depthmap, intrinsics, additional_quantities_to_resize = self._crop_resize_if_necessary( # type: ignore
                image=image,
                resolution=resolution,
                depthmap=depthmap,
                intrinsics=intrinsics,
                additional_quantities=additional_quantities_to_resize,
            )
            non_ambiguous_mask = additional_quantities_to_resize[0]

            # Build view dict following the standard format
            view = dict(
                img=image,
                depthmap=depthmap,
                camera_pose=c2w_pose,  # cam2world
                camera_intrinsics=intrinsics,
                non_ambiguous_mask=non_ambiguous_mask,
                dataset="NuScenes",
                label=sample['scene_token'],
                instance=f"{cam_type}/{cam_sd['token']}",
            )
            
            views.append(view)
        
        return views
