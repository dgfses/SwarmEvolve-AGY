"""Baseline initial program for Circle Packing in the Unit Square (n = 26)."""

import numpy as np


def run_packing():
    """Place 25 circles on a 5x5 grid plus 1 small circle in a gap."""
    n = 26
    centers = np.zeros((n, 2), dtype=np.float64)
    radii = np.zeros(n, dtype=np.float64)

    # 5x5 uniform grid (25 circles)
    grid_r = 0.085
    idx = 0
    for i in range(5):
        for j in range(5):
            centers[idx] = [0.1 + 0.2 * i, 0.1 + 0.2 * j]
            radii[idx] = grid_r
            idx += 1

    # 26th circle placed in the diagonal gap between 4 grid circles
    centers[25] = [0.2, 0.2]
    dist_to_neighbor = np.sqrt(0.1**2 + 0.1**2)
    radii[25] = max(0.0, dist_to_neighbor - grid_r - 1e-4)

    return centers, radii, float(np.sum(radii))
