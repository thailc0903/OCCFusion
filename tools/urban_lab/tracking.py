"""Causal association of saved CenterPoint boxes in global XY, for review only."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    number: int
    category: str
    x: np.ndarray
    covariance: np.ndarray
    last_seen: float


class Tracker:
    def __init__(self):
        self.last = None
        self.active = []
        self.counter = 0

    def update(self, seconds, boxes):
        if not np.isfinite(seconds) or (self.last is not None and seconds <= self.last):
            raise ValueError('Expected increasing sample time')
        dt = 0 if self.last is None else seconds-self.last
        self.last = seconds
        transition = np.eye(4)
        transition[:2,2:] = dt*np.eye(2)
        acceleration = np.vstack((dt**2/2*np.eye(2),dt*np.eye(2)))
        noise = np.diag([.36,.36,4.,4.])
        self.active = [t for t in self.active if seconds-t.last_seen <= 1.2]
        for t in self.active:
            t.x = transition @ t.x
            t.covariance = transition @ t.covariance @ transition.T + 4*acceleration@acceleration.T
        measurements = []
        for b in boxes:
            if b['detection_name'] in ('traffic_cone','barrier') or not .25 <= b['detection_score'] <= 1:
                continue
            vector = np.array([*b['translation'][:2],*b['velocity']],float)
            if vector.shape == (4,) and np.isfinite(vector).all():
                measurements.append((b['detection_name'],vector))
        costs = np.full((len(self.active),len(measurements)),1e6)
        for i,t in enumerate(self.active):
            inv = np.linalg.inv(t.covariance+noise)
            for j,(category,vector) in enumerate(measurements):
                if category==t.category:
                    error = vector-t.x
                    distance = error@inv@error
                    if distance <= 13.28 and np.linalg.norm(error[:2]) < 4:
                        costs[i,j] = distance
        matched = set()
        for i,j in zip(*linear_sum_assignment(costs)):
            if costs[i,j] > 13.28:
                continue
            t = self.active[i]
            gain = t.covariance @ np.linalg.inv(t.covariance+noise)
            t.x += gain @ (measurements[j][1]-t.x)
            t.covariance = (np.eye(4)-gain) @ t.covariance
            t.last_seen = seconds
            matched.add(j)
        for j,(category,vector) in enumerate(measurements):
            if j not in matched:
                self.counter += 1
                self.active.append(Track(self.counter,category,vector,noise.copy(),seconds))
        return [dict(id=t.number,category=t.category,global_xy_vxy=t.x.tolist(),
                     predicted_only=t.last_seen != seconds) for t in self.active]


def replay(path):
    from .stream_features import frames, DATA
    raw = json.loads(Path(path).read_bytes())['results']
    timestamps = {s['token']:s['timestamp'] for s in json.loads((DATA/'v1.0-mini/sample.json').read_bytes())}
    result = {}
    for row in frames()['validation']:
        if row['frame']==0:
            tracker = Tracker()
        token = row['token']
        if any(b['sample_token']!=token for b in raw[token]):
            raise ValueError('Unexpected detection token')
        result[token] = dict(scene=row['scene'],tracks=tracker.update(timestamps[token]/1e6,raw[token]))
    return result
