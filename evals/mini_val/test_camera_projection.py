"""Every mini_val LiDAR keyframe × every camera, against the nuScenes SDK."""
import json
from pathlib import Path

import numpy as np
import pytest
from nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points
from PIL import Image
from pyquaternion import Quaternion

from web.backend.app.camera_projection import CHANNELS, camera_from_lidar, project_points

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/nuscenes'


@pytest.fixture(scope='module')
def catalog():
    return NuScenes(version='v1.0-mini', dataroot=str(DATA), verbose=False)


@pytest.fixture(scope='module', params=range(81), ids=lambda i: f'frame-{i:02}')
def frame(catalog, request):
    row = json.loads((ROOT / 'work_dirs/benchmark_mini_val/manifest.json').read_bytes())['frames'][request.param]
    sample = catalog.get('sample', row['sample_token'])
    lidar = catalog.get('sample_data', sample['data']['LIDAR_TOP'])
    assert lidar['token'] == row['lidar_sample_data_token']
    assert lidar['timestamp'] == row['reference_timestamp_us']
    cloud = LidarPointCloud.from_file(str(DATA / lidar['filename']))
    return sample, lidar, cloud.points.astype(np.float64)


@pytest.mark.parametrize('channel', CHANNELS)
def test_projection_and_frustum(catalog, frame, channel):
    sample, lidar, points = frame
    cam = catalog.get('sample_data', sample['data'][channel])
    assert cam['is_key_frame'] and cam['sample_token'] == sample['token']
    width, height = cam['width'], cam['height']
    with Image.open(DATA / cam['filename']) as image:
        assert image.size == (width, height)
    lc = catalog.get('calibrated_sensor', lidar['calibrated_sensor_token'])
    le = catalog.get('ego_pose', lidar['ego_pose_token'])
    cc = catalog.get('calibrated_sensor', cam['calibrated_sensor_token'])
    ce = catalog.get('ego_pose', cam['ego_pose_token'])
    intrinsic = np.asarray(cc['camera_intrinsic'])
    matrix = camera_from_lidar(lc, le, cc, ce)
    projected = project_points(points[:3].T, matrix, intrinsic, width, height)

    # SDK forward and inverse operations keep the two ego poses distinct.
    cloud = LidarPointCloud(points.copy())
    for pose in (lc, le):
        cloud.rotate(Quaternion(pose['rotation']).rotation_matrix)
        cloud.translate(np.array(pose['translation']))
    for pose in (ce, cc):
        cloud.translate(-np.array(pose['translation']))
        cloud.rotate(Quaternion(pose['rotation']).rotation_matrix.T)
    depth = cloud.points[2]
    uv = view_points(cloud.points[:3], intrinsic, normalize=True)
    visible = ((depth > 1) & (uv[0] > 1) & (uv[0] < width - 1)
               & (uv[1] > 1) & (uv[1] < height - 1))
    assert visible.any()
    np.testing.assert_array_equal(projected[:, 0], np.flatnonzero(visible))
    np.testing.assert_allclose(projected[:, 1:3], uv[:2, visible].T, atol=1e-6, rtol=0)
    np.testing.assert_allclose(projected[:, 3], depth[visible], atol=1e-9, rtol=0)
