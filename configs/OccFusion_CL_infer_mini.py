"""GT-free nuScenes mini inference config for Camera + LiDAR (C+L) OccFusion.

Inherits OccFusion_infer_mini.py without modifying any frozen baseline config.
"""

_base_ = ['OccFusion_infer_mini.py']

load_from = 'ckpt/Cam_Lidar_Atten3D.pth'
use_lidar = True
use_radar = False

model = dict(
    use_lidar=True,
    use_radar=False,
    view_transformer=dict(
        use_lidar=True,
        use_radar=False,
    ),
)
