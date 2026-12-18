"""Deterministic application-level impairments for the bounded loopback lab."""
import base64
import json
import random
import zlib
from collections import Counter


def compact_record(line):
    """Lossless packed point rows in NDJSON, prepared with the other sensor packets."""
    import numpy as np
    row = json.loads(line)
    if row['kind'] not in ('car','lidar','radar'):
        return line
    cloud = np.asarray(row.pop('points'),dtype='<f8')
    if row['kind']!='car' and not cloud[:,-1].any():
        row['synchronous'] = True
        cloud = cloud[:,:-1]
    row['points_f64le'] = base64.b64encode(cloud.tobytes()).decode()
    return json.dumps(row,separators=(',',':'))+'\n'


def parity(lines, stamp, compact=False):
    """Split the parity block when needed to fit the UDP payload limit."""
    value = 0
    crc = {}
    size = 0
    for line in lines:
        raw = line.rstrip('\n').encode()
        kind = raw.split(b'"kind":"',1)[1].split(b'"',1)[0].decode()
        crc[kind] = zlib.crc32(raw)
        size = max(size,len(raw))
        value ^= int.from_bytes(raw,'little')
    if size>65507 or len(crc)!=len(lines):
        raise ValueError('Expected unique sensor records of UDP size')
    block = value.to_bytes(size,'little')
    chunks = (block,) if compact and size<=48000 else (block[:size//2],block[size//2:])
    return [json.dumps(dict(v=3,kind='xor',us=stamp,part=i,parts=len(chunks),crc=crc,
                 payload=base64.b64encode(part).decode()),separators=(',',':'))+'\n'
            for i,part in enumerate(chunks)]


def recover(lines,parts,stamp):
    if not 1<=len(parts)<=2:
        return None
    try:
        parts = sorted(parts,key=lambda p:p['part'])
        crc = parts[0]['crc']
        if any(p['part']!=i or p.get('parts',2)!=len(parts) or p['us']!=stamp or p['crc']!=crc
               for i,p in enumerate(parts)):
            return None
        if not isinstance(crc,dict) or len(crc)!=len(lines)+1 or len(crc)>6:
            return None
        missing = set(crc)
        block = b''.join(base64.b64decode(p['payload'],validate=True) for p in parts)
        if len(block)>65507:
            return None
        value = int.from_bytes(block,'little')
        for raw,row in lines:
            if row['us']!=stamp or zlib.crc32(raw)!=crc[row['kind']]:
                return None
            missing.remove(row['kind'])
            value ^= int.from_bytes(raw,'little')
        raw = value.to_bytes(len(block),'little').rstrip(b'\0')
        kind = missing.pop()
        if zlib.crc32(raw)!=crc[kind]:
            return None
        row = json.loads(raw)
        if row['us']==stamp and row['kind']==kind and kind in ('camera','lidar','pose','radar','car'):
            return row
    except (ValueError,KeyError,TypeError,OverflowError,RecursionError):
        return None


class Channel:
    def __init__(self,seed,loss,fec,compact=False):
        self.rng = random.Random(seed)
        self.loss = loss
        self.fec = fec
        self.compact = compact
        self.sent = Counter()
        self.lost = Counter()
        self.bytes = 0
        self.delays = []

    def scan(self,lines,stamp):
        delay = self.rng.uniform(4,12)
        self.delays.append(delay)
        out = []
        extra = parity(lines,stamp,self.compact) if self.fec else []
        for line in lines+extra:
            kind = line.split('"kind":"',1)[1].split('"',1)[0]
            self.sent[kind]+=1
            if self.rng.random()<self.loss:
                self.lost[kind]+=1
            else:
                self.bytes+=len(line)
                out.append(line)
        for _ in range(2-len(extra)):
            # Keep the sensor loss pattern identical for paired runs.
            self.rng.random()
        return delay,out

    def stats(self):
        d = self.delays
        return dict(fec=self.fec,compact=self.compact,loss=self.loss,attempted=self.sent,lost=self.lost,
                    sent_bytes=self.bytes,delay_ms=[min(d),sum(d)/len(d),max(d)])
