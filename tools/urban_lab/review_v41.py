"""Offline review mask. Never replace the primary velocity or raw forecast."""
import numpy as np
import cv2
from . import stream_flow as flow
from .algorithms import conservative_alerts, evidence_score

OBSTACLES = [1,*flow.DYNAMIC_CLASS_IDS,8,15,16]


def occupied(labels):
    return np.isin(labels,OBSTACLES)


def confirmed(labels,points):
    support = evidence_score(labels,points)
    return flow.depth_supported(labels,support,conservative_alerts(labels,support))


def coherent(labels,points):
    """Reject single-height fringe columns without a return or VRU evidence."""
    band = labels[...,4:14]
    strong = (occupied(band).sum(-1)>=2) | np.isin(band,[2,6,7,8]).any(-1)
    cells = np.floor(points*2+[100,100,10]).astype(np.int32)
    valid = ((cells[:,:2]>=0)&(cells[:,:2]<200)).all(1)&(cells[:,2]>=4)&(cells[:,2]<14)
    x,y = cells[valid,:2].T
    strong[:,x,y] = True
    return strong


def masks(primary,tracked,narrow,points):
    # Tangential tracks are a separate hypothesis for review. Keep supported
    # vehicle margins even where the primary motion disagrees at a boundary.
    keep = confirmed(tracked,points)
    margin = flow.persistent_margin(tracked,keep,points)
    track = occupied(tracked)&keep[...,None]
    other = occupied(narrow)&confirmed(narrow,points)[...,None]
    base = track|other|margin
    strong = ((track&coherent(tracked,points)[...,None]) |
              (other&coherent(narrow,points)[...,None]))
    primary_columns = occupied(primary[...,4:14]).any(-1)
    nearby = np.stack([cv2.dilate(a.astype('uint8'),None)>0 for a in primary_columns])
    # Preserve thin silhouettes in motion, where a hit in the *current*
    # column is not expected. Conversely use temporal persistence to
    # distinguish a single splat from a consistent thin surface.
    moving = (track&np.isin(tracked,flow.DYNAMIC_CLASS_IDS)) | (other&np.isin(narrow,flow.DYNAMIC_CLASS_IDS))
    fixed = (track&np.isin(tracked,[1,15,16])) | (other&np.isin(narrow,[1,15,16]))
    # Require physical support for static returns. Expand LiDAR by one
    # cell to tolerate voxel quantisation and angled surfaces.
    hit = np.zeros((200,200),np.uint8)
    xyz = np.floor(points*2+[100,100,10]).astype(np.int32)
    valid = ((xyz[:,:2]>=0)&(xyz[:,:2]<200)).all(1)&(xyz[:,2]>=4)&(xyz[:,2]<14)
    hit[tuple(xyz[valid,:2].T)] = 1
    close = cv2.dilate(hit,None)>0
    protected = (base&~fixed) | moving | margin
    anchored = protected | (fixed&close[...,None])
    solid = fixed[...,4:14].sum(-1)>=2
    supported = anchored | (fixed&solid[...,None])
    # A track may change lateral motion faster than the Doppler estimate.
    # Preserve VRU columns and require a local second witness for other
    # track-only projections.
    vru = (track&np.isin(tracked,[2,6,7,8])) | (other&np.isin(narrow,[2,6,7,8]))
    backed = other|vru|(base&nearby[...,None])
    return dict(witness=base,vertical=strong|margin,
                supported=supported,backed=backed,combined=(supported&backed)|vru)
