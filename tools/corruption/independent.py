"""Read a deterministic held-out selection from the existing partial trainval archive."""
import hashlib
import json
from pathlib import Path


class IndexedValidation:
    def __init__(self, root, count):
        from nuscenes.utils.splits import val, mini_train, mini_val
        self.root = root.resolve()
        info = json.loads((root/'index.json').read_bytes())
        tables = json.loads((root/'tables.json').read_bytes())
        if info.get('split','val')!='val':
            raise ValueError('Expected nuScenes validation')
        eligible = set(val)-set(mini_train)-set(mini_val)-set(info['excluded'])
        tables['sensor'] = {s['token']:s for s in json.loads((root/'v1.0-trainval/sensor.json').read_bytes())}
        samples = json.loads((root/'v1.0-trainval/sample.json').read_bytes())
        tables['sample'] = {s['token']:s for s in samples}
        scenes = json.loads((root/'v1.0-trainval/scene.json').read_bytes())
        self.scene = [s for s in scenes if s['name'] in eligible]
        by_name = {s['name']:s for s in self.scene}
        records = {s['filename']:s for s in tables['sample_data'].values()}
        self.tables = tables
        self.frames = []
        chosen = set()
        # One complete window per scene. Select before opening any ground truth.
        for token,row in sorted(info['selected'].items(),key=lambda item:hashlib.sha256(item[0].encode()).digest()):
            name = row['scene']
            packet = row['packet']
            if name not in eligible or name in chosen or len(packet)!=14:
                continue
            if not all((root/p).is_file() for p in packet.values()):
                continue
            sample = tables['sample'][token]
            data = {k:records[v]['token'] for k,v in packet.items() if not k.startswith('LIDAR_PREV')}
            if sample['scene_token']!=by_name[name]['token'] or len(data)!=12:
                raise ValueError('Inconsistent validation packet')
            sample['data'] = data
            stamp = records[packet['LIDAR_TOP']]['timestamp']
            for filename in packet.values():
                sd = records[filename]
                if sd['sample_token']!=token or sd['timestamp']>stamp or sd['ego_pose_token'] not in tables['ego_pose']:
                    raise ValueError('Noncausal or incomplete packet')
                sd['prev'] = sd['prev'] if sd['prev'] in [records[p]['token'] for p in packet.values()] else ''
            self.frames.append((name,row['frame'],token,Path(packet['LIDAR_TOP']).name+'.npy'))
            chosen.add(name)
            if len(chosen)==count:
                break
        if len(chosen)!=count:
            raise ValueError(f'Only {len(chosen)} complete independent scenes')

    def get(self,key,token):
        return self.tables[key][token]

    def get_sample_data_path(self,token):
        path = (self.root/self.get('sample_data',token)['filename']).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Unexpected sensor path')
        return path
