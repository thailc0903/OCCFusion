"""Bounded interleaved row/diagonal XOR codec for UDP lab telemetry."""
import os
import struct
import zlib
import random
from functools import lru_cache
from collections import Counter
import numpy as np

HEADER = struct.Struct('!2sQHHIII')
SIZE = 1200-HEADER.size
LANES = int(os.getenv('DRONE_V41_LANES','12'))
if LANES not in (12,32):
    raise ValueError('Expected 12 or 32 FEC lanes on both endpoints')


def pack_sensor(line):
    import json,base64
    row = json.loads(line)
    if row['kind'] not in ('lidar','car','radar'):
        return line
    cloud = np.asarray(row['points'])
    cm = np.rint(cloud[:,:3]*100)
    if abs(cm).max()>32767:
        return line
    del row['points']
    row['xyz_cm'] = base64.b64encode(cm.astype('<i2').tobytes()).decode()
    row['aux'] = base64.b64encode(cloud[:,3:].astype('<f4').tobytes()).decode()
    return json.dumps(row,separators=(',',':'))+'\n'


def encode(raw,seq,previous=None):
    if not 0<len(raw)<=SIZE*256:
        raise ValueError('Frame outside codec budget')
    n = (len(raw)+SIZE-1)//SIZE
    data = np.frombuffer(raw.ljust(n*SIZE,b'\0'),np.uint8).reshape(n,SIZE)
    rows = np.zeros((LANES,SIZE),np.uint8)
    diagonal = rows.copy()
    for i,block in enumerate(data):
        rows[i%LANES] ^= block
        diagonal[(i//LANES+i%LANES)%LANES] ^= block
    if previous is not None:
        diagonal ^= np.roll(previous,1,axis=0)
    crc = zlib.crc32(raw)
    packets = []
    for i,block in enumerate([*data,*rows,*diagonal]):
        prefix = HEADER.pack(b'F4',seq,n,i,len(raw),crc,0)
        data_bytes = block.tobytes()
        check = zlib.crc32(data_bytes,zlib.crc32(prefix[:-4]))
        packets.append(prefix[:-4]+struct.pack('!I',check)+data_bytes)
    return packets,rows


def unpack(packet):
    if len(packet)!=1200:
        return None
    magic,seq,n,i,length,crc,check = HEADER.unpack_from(packet)
    if (magic!=b'F4' or not 1<=n<=256 or not (n-1)*SIZE<length<=n*SIZE or i>=n+2*LANES
            or zlib.crc32(packet[:HEADER.size-4]+packet[HEADER.size:])!=check):
        return None
    return seq,n,i,length,crc,np.frombuffer(packet,np.uint8,offset=HEADER.size)


@lru_cache(maxsize=64)
def _groups(n,lanes):
    groups = [[] for _ in range(2*lanes)]
    for i in range(n):
        groups[i%lanes].append(i)
        groups[lanes+(i//lanes+i%lanes)%lanes].append(i)
    return tuple(map(tuple,groups))


def decode(packets,previous=None,*,validated=False):
    parts = {}
    key = None
    for packet in packets:
        item = packet if validated else unpack(packet)
        if item is None:
            continue
        seq,n,i,length,crc,v = item
        if key is not None and key!=(seq,n,length,crc):
            raise ValueError('Mixed frame')
        key = seq,n,length,crc
        parts[i] = v
    if key is None:
        return None
    for _ in range(2*LANES):
        if all(i in parts for i in range(n)):
            break
        changed = False
        for lane in range(2*LANES):
            if n+lane not in parts or (lane>=LANES and seq and previous is None):
                continue
            ids = _groups(n,LANES)[lane]
            absent = [i for i in ids if i not in parts]
            if len(absent)!=1:
                continue
            block = parts[n+lane].copy()
            if lane>=LANES and seq:
                block ^= previous[(lane-1)%LANES]
            for i in ids:
                if i in parts:
                    block ^= parts[i]
            parts[absent[0]] = block
            changed = True
        if not changed:
            break
    if not all(i in parts for i in range(n)):
        return None
    raw = b''.join(parts[i].tobytes() for i in range(n))[:length]
    if zlib.crc32(raw)!=crc:
        return None
    rows = np.zeros((LANES,SIZE),np.uint8)
    for i in range(n):
        rows[i%LANES] ^= parts[i]
    return raw,rows


class BurstChannel:
    def __init__(self,seed):
        self.random = random.Random(seed)
        self.bad = False
        self.count = Counter()

    def transmit(self,packets):
        for p in packets:
            self.count['total']+=1
            if self.random.random() < (.4 if self.bad else .004):
                self.bad = not self.bad
            if self.bad:
                self.count['lost']+=1
            else:
                yield p


def receive(lines):
    seq,packets,previous = 0,{},None
    for packet in lines:
        if packet.startswith(b'F4'):
            item = unpack(packet)
            if item is not None and item[0]==seq:
                packets[item[2]]=item
        elif packet.startswith(b'END4') and len(packet)==20:
            end = int.from_bytes(packet[4:12],'big')
            if end<seq:
                continue
            if end!=seq:
                raise ValueError('Missing simulated tick marker')
            result = decode(packets.values(),previous,validated=True)
            packets = {}
            previous = result[1] if result else None
            if result:
                yield from result[0].splitlines()
            else:
                # The marker carries no measurements. Never manufacture an observation.
                import json
                yield json.dumps(dict(kind='tick',v=3,us=int.from_bytes(packet[12:],'big'),
                                      simulated=True,erased=True)).encode()
            seq+=1
