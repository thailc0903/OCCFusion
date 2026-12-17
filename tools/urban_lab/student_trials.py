"""Controlled v7/v8 inference ablations. Never modify the parent checkpoints."""
from pathlib import Path
import hashlib
import sys
import torch


def compose(root):
    paths = [Path('work/lab-next9/student-v4.pt'),Path('work/lab-next10/student-v5.pt')]
    a,b = [torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    if a['train']!=b['train'] or a['init_sha256']!=b['init_sha256']:
        raise ValueError('Different parent datasets or weights')
    for k,v in a['state'].items():
        if k in ('head.2.weight','head.2.bias'):
            b['state'][k][7::17].copy_(v[7::17])
        elif not torch.equal(v,b['state'][k]):
            raise ValueError('Incompatible backbone')
    for k in ('correction.2.weight','correction.2.bias'):
        b['state'][k][2::3].zero_()
    b.update(train_s=0.,loss=[],parents=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
    for version in ('v7','v8'):
        torch.save(dict(b,lidar_gate=version=='v8'),root/(version+'.pt'))


if __name__=='__main__':
    compose(Path(sys.argv[1]))
