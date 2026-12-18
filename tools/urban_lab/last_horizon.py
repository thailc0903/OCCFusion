"""Low-latency CPU path for the final horizon of a recorded replay."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import threading
import numpy as np
import cv2
from . import stream_flow as flow


def compile_forecast(*,all_steps=False):
    if not ((all_steps or (flow.PROPAGATE and flow.DIAGONAL)) and flow.EXTENDED and flow.SLOW_FILL):
        raise ValueError('Native forecast requires the v12 motion guards')
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch)/'forecast.so'
        subprocess.run(['g++','-O3','-ffp-contract=off','-fPIC','-shared',
                        str(Path(__file__).with_suffix('.cpp')),'-o',str(path)],check=True)
        lib = ctypes.CDLL(str(path))
        kernel = lib.forecast_all if all_steps else lib.forecast
    kernel.restype = None
    def ptr(kind,shape):
        return np.ctypeslib.ndpointer(dtype=kind,shape=shape,flags='C_CONTIGUOUS')
    grid = ptr(np.uint8,(200,200,16))
    kernel.argtypes = [grid,ptr(np.float32,(200,200)),ptr(np.float32,(200,200,2)),ptr(np.uint8,(256,)),grid]
    if all_steps:
        kernel.argtypes = kernel.argtypes[:-1]+[ptr(np.uint8,(3,200,200,16)),ptr(np.int32,(3,)),
                                               ptr(np.int32,(3,640000)),ptr(np.float32,(3,640000,2))]
    dynamic = np.pad(flow.DYNAMIC.astype(np.uint8),(0,239))
    scratch = threading.local()
    def forecast(labels,raster,speed):
        if not np.isfinite(speed).all() or labels.max()>=17:
            raise ValueError('Invalid velocity or semantic grid')
        if all_steps:
            out = np.empty((3,*labels.shape),'uint8')
            counts = np.zeros(3,np.int32)
            if not hasattr(scratch,'indices'):
                scratch.indices = np.empty((3,640000),np.int32)
                scratch.vectors = np.empty((3,640000,2),'f')
            indices,vectors = scratch.indices,scratch.vectors
            kernel(labels,np.ascontiguousarray(raster[18],dtype='f'),np.ascontiguousarray(speed,dtype='f'),
                   dynamic,out,counts,indices,vectors)
            return out,[(i[:n].copy(),v[:n].copy()) for n,i,v in zip(counts,indices,vectors)]
        out = np.empty_like(labels)
        kernel(labels,np.ascontiguousarray(raster[18],dtype=np.float32),
               np.ascontiguousarray(speed,dtype=np.float32),dynamic,out)
        return out
    if all_steps:
        channels = ptr(np.float32,(200,200,4))
        vector = ptr(np.float32,(200,200,2))
        lib.apply_relative.argtypes = [vector,vector,ctypes.c_float,vector]
        lib.apply_relative.restype = ctypes.c_int
        def relative(speed,correction,gain):
            out = np.empty((200,200,2),'f')
            if not 0<=gain<=1 or not lib.apply_relative(speed,correction,gain,out):
                raise ValueError('Invalid recurrent residual')
            return out
        forecast.relative = relative
        lib.radar_consensus.argtypes = [channels,channels,channels,ptr(np.float32,(200,200,2))]
        lib.radar_consensus.restype = None
        def velocity(raster):
            radar = np.empty((200,200,4),'f')
            radar[...,:3] = np.moveaxis(raster[18:21],0,-1)
            radar[...,3] = raster[19]**2+raster[20]**2
            sums = cv2.boxFilter(radar,-1,(7,7),normalize=False,borderType=cv2.BORDER_CONSTANT)
            wide = cv2.boxFilter(radar,-1,(11,11),normalize=False,borderType=cv2.BORDER_CONSTANT)
            near = cv2.sepFilter2D(radar,-1,flow.DISTANCE_KERNEL,flow.DISTANCE_KERNEL,
                                   borderType=cv2.BORDER_CONSTANT)
            speed = np.empty((200,200,2),'f')
            lib.radar_consensus(sums,wide,near,speed)
            return speed
        forecast.velocity = velocity
    return forecast
