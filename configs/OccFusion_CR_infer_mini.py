"""GT-free nuScenes mini inference config for Camera + Radar (C+R) OccFusion.

Inherits OccFusion_infer_mini.py without modifying any frozen baseline config.
"""

_base_ = ['OccFusion_infer_mini.py']

load_from = 'ckpt/Cam_Radar_Atten3D.pth'
use_lidar = False
use_radar = True

model = dict(
    use_lidar=False,
    use_radar=True,
    view_transformer=dict(
        use_lidar=False,
        use_radar=True,
    ),
)
