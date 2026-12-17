import base64
import io
import json
import tarfile

import cv2
import numpy as np
import pytest

from tools.urban_lab.live import image
from tools.urban_lab.stream_flow import DYNAMIC, radar_velocity
from tools.urban_lab.trainval import extract


def test_render_preserves_all_semantic_colors():
    grid = np.random.default_rng(42).integers(0,17,(200,200,16),dtype=np.uint8)
    grid[:5] = 0
    top = grid[...,0].copy()
    for plane in grid.transpose(2,0,1):
        top[plane!=0] = plane[plane!=0]
    index = (top!=0).astype('uint8')+DYNAMIC[top]
    expected = np.array([[30,22,13],[143,108,77],[74,188,255]],np.uint8)[index.T[::-1]]
    rendered = cv2.imdecode(np.frombuffer(base64.b64decode(image(grid)),np.uint8),cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(expected,rendered)


@pytest.mark.parametrize('other',[None,.5,-.5])
def test_doppler_shrinkage_is_conditional(other):
    x = np.zeros((24,200,200),np.float32)
    x[18,10,10],x[19,10,10] = 1,.5
    if other is not None:
        x[18,10,15],x[19,10,15] = 1,other
    speed = [radar_velocity(x,True,True,shrink=flag)[10,10,0] for flag in (False,True)]
    if other == -.5:
        assert 0 < speed[1] < speed[0]
    else:
        assert speed[0] == speed[1]


def test_tar_subset_has_no_side_effects_outside_allowlist(tmp_path):
    (tmp_path/'index.json').write_text(json.dumps(dict(files=['samples/a.bin'])))
    source = io.BytesIO()
    with tarfile.open(fileobj=source,mode='w:gz') as archive:
        for name in ('./samples/a.bin','samples/b.bin','../bad.bin'):
            entry = tarfile.TarInfo(name)
            entry.size = 4
            archive.addfile(entry,io.BytesIO(b'data'))
    source.seek(0)
    extract(tmp_path,False,source)
    assert (tmp_path/'samples/a.bin').read_bytes()==b'data'
    assert not (tmp_path/'samples/b.bin').exists()
