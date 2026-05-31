"""Phasor FLIM visualization and 3D volume assembly."""
import numpy as np
import matplotlib.pyplot as plt
from .phasor import calculate_phasor

def phasor_image(flim_cube: np.ndarray, dt: float, freq: float):
    """Compute phasor map from FLIM image cube [x, y, bins]."""
    H, W, N = flim_cube.shape
    g_map = np.zeros((H, W))
    s_map = np.zeros((H, W))
    for i in range(H):
        for j in range(W):
            g, s = calculate_phasor(flim_cube[i,j], dt, freq)
            g_map[i,j], s_map[i,j] = g, s
    return g_map, s_map

def assemble_3d_phasor_volume(z_slices: list, dt: float, freq: float):
    """Stack per-depth phasor maps into 3D volume [z, x, y, 2]."""
    maps = [phasor_image(sl, dt, freq) for sl in z_slices]
    g_vol = np.stack([m[0] for m in maps])
    s_vol = np.stack([m[1] for m in maps])
    return g_vol, s_vol
