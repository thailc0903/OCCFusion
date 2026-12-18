import json
from collections import Counter

import pytest

from tools.drone_stream.network import parity, Channel
from tools.drone_stream.__main__ import packet_groups


def packet(kind):
    return json.dumps(dict(v=3,seq=7,us=10,kind=kind,data=kind*30),separators=(',',':'))+'\n'


@pytest.mark.parametrize('binary',[True,False])
@pytest.mark.parametrize('loss',[(),(0,),(1,),(2,),(0,2),(1,3),(1,4)])
def test_erasure(binary,loss):
    lines = [packet(k) for k in ('pose','lidar','camera')]
    wire = lines+parity(lines,10)
    sent = [s for i,s in enumerate(wire) if i not in loss]+[packet('tick')]
    counts = Counter()
    _,rows,_ = next(packet_groups([s.encode() if binary else s.strip() for s in sent],
                                   parsed=True,fec_stats=counts))
    expected = [json.loads(s) for i,s in enumerate(lines) if i not in loss or len(loss)==1]
    assert sorted(rows,key=lambda r:r['kind'])==sorted(expected,key=lambda r:r['kind'])
    assert sum(counts.values())==int(len(loss)==1)


def test_no_mixing_or_corrupt_repair():
    lines = [packet('pose'),packet('camera')]
    for data in (parity(lines,11),parity(lines,10)):
        sent = [lines[0].replace('posepose','changed')]+data+[packet('tick')]
        assert len(next(packet_groups(sent,parsed=True,fec_stats=Counter()))[1])==1


def test_identical_channel():
    a,b = Channel(12,.01,False),Channel(12,.01,True)
    lines = [packet('pose'),packet('camera')]
    for _ in range(1000):
        delay,plain = a.scan(lines,10)
        other,protected = b.scan(lines,10)
        assert 4<=delay==other<=12
        assert plain==[s for s in protected if json.loads(s)['kind']!='xor']
    assert a.lost['pose']==b.lost['pose']>0


@pytest.mark.parametrize('kind,n',[('lidar',5),('radar',7),('car',3)])
@pytest.mark.parametrize('offset',[0,-10])
def test_packed_recovery(kind,n,offset):
    import numpy as np
    from tools.drone_stream.telemetry import decode
    from tools.drone_stream.network import compact_record
    cloud = np.random.default_rng(12).random((500,n))
    cloud[:,-1] = offset
    original = json.dumps(dict(v=3,seq=7,us=10,kind=kind,points=cloud.tolist()))
    line = compact_record(original)
    parts = parity([line,packet('pose')],10,True)
    assert len(parts)==1 and len(parts[0])<=65507
    counts = Counter()
    _,rows,_ = next(packet_groups([packet('pose'),*parts,packet('tick')],parsed=True,fec_stats=counts))
    assert counts=={kind:1}
    np.testing.assert_array_equal(decode(rows[-1])[-1],decode(original)[-1])
    for invalid in [dict(points=[]),dict(points_f64le='AA=='),dict(synchronous=1)]:
        with pytest.raises(ValueError):
            decode({**rows[-1],**invalid})
