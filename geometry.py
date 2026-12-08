"""geometry.py - tiny point-cloud helpers shared by every scene.

A "cloud" is a dict of numpy arrays, one entry per point: position, surface normal (for
shading), base colour, plus an optional twinkle (amplitude / cycles-per-loop / phase).
Nothing here is a mesh: scenes are just points + normals.
"""
import math

import numpy as np

TAU = 2 * math.pi


def cloud(pos, nrm, col, spec=0.0, amp=0.0, cyc=1, ph=0.0):
    """Pack arrays into a point-cloud dict (scalars are broadcast)."""
    pos = np.asarray(pos, np.float32)
    n = len(pos)
    nrm = np.asarray(nrm, np.float32)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)

    def per_point(x):
        return np.broadcast_to(np.asarray(x, np.float32), (n,)).copy()

    return dict(
        pos=pos, nrm=nrm,
        col=np.broadcast_to(np.asarray(col, np.float32), (n, 3)).copy(),
        spec=per_point(spec), amp=per_point(amp),
        cyc=per_point(cyc), ph=per_point(ph),
    )


def merge(clouds):
    return {k: np.concatenate([c[k] for c in clouds]) for k in clouds[0]}


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def unit_sphere(rng, n):
    u = rng.normal(size=(n, 3)).astype(np.float32)
    return u / np.linalg.norm(u, axis=1, keepdims=True)
