"""Compare AM2 and PC slopes for D^alpha x = t, D^alpha y = x."""

import argparse
import csv
from math import gamma
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve


ALPHA = 0.25


def mesh_indices(inverse_h, mesh):
    """Return integer nodes on the lattice whose spacing is the smallest step."""
    if mesh == "uniform":
        return np.arange(inverse_h + 1)

    finest_count = inverse_h**3
    step = finest_count // inverse_h
    nodes = list(range(0, finest_count // 2 + 1, step))
    while step > 1:
        step //= 2
        nodes.append(nodes[-1] + step)
    nodes.extend(range(nodes[-1] + 1, finest_count + 1))
    return np.array(nodes)


def discrete_solutions(indices):
    # AM2 gives the exact x at the nodes because its forcing is affine.
    lattice = np.arange(indices[-1] + 1) / indices[-1]
    nodes = lattice[indices]
    steps = np.diff(nodes)
    x = nodes ** (1 + ALPHA) / gamma(2 + ALPHA)
    x_slopes = np.diff(x) / steps

    # I_h x is a sum of ramps with these changes in slope. The AB1
    # approximation to the forcing t is a sum of steps with these jumps.
    # A convolution on the finest lattice evaluates both discrete histories.
    slope_changes = np.zeros_like(lattice)
    slope_changes[indices[:-1]] = np.diff(x_slopes, prepend=0.0)
    forcing_jumps = np.zeros_like(lattice)
    forcing_jumps[indices[1:]] = steps
    am2 = fftconvolve(slope_changes, lattice ** (1 + ALPHA))[indices] / gamma(2 + ALPHA)
    x_predictor = fftconvolve(forcing_jumps, lattice**ALPHA)[indices] / gamma(1 + ALPHA)
    am2[0] = x_predictor[0] = 0.0
    diagonal = np.r_[0.0, steps**ALPHA] / gamma(2 + ALPHA)
    pc = am2 + diagonal * (x_predictor - x)
    return nodes, am2, pc


def weighted_error(nodes, values):
    # On a cell the signed error is slope*t^(1-alpha) - c*t^(1+alpha).
    # Its absolute maximum is attained at an endpoint or a stationary point.
    slopes = np.diff(values) / np.diff(nodes)
    c = 1 / gamma(1 + 2 * ALPHA)
    stationary = (np.maximum(slopes, 0) * (1 - ALPHA) / (c * (1 + ALPHA))) ** (1 / (2 * ALPHA))
    candidates = np.stack((nodes[:-1], nodes[1:], np.clip(stationary, nodes[:-1], nodes[1:])))
    errors = abs(slopes * candidates ** (1 - ALPHA) - c * candidates ** (1 + ALPHA))
    row, cell = np.unravel_index(np.argmax(errors), errors.shape)
    return errors[row, cell], candidates[row, cell], cell


def check_direct(nodes, am2, pc, cells):
    """Check both endpoints of the extremal cells using direct product integration."""
    x = nodes ** (1 + ALPHA) / gamma(2 + ALPHA)
    steps = np.diff(nodes)
    x_slopes = np.diff(x) / steps
    for cell in cells:
        for n in (cell, cell + 1):
            if n == 0:
                continue
            distance = nodes[n] - nodes[: n + 1]
            am_weights = -np.diff(distance ** (1 + ALPHA)) / gamma(2 + ALPHA)
            ab_weights = -np.diff(distance**ALPHA) / gamma(1 + ALPHA)
            am_direct = np.sum(am_weights * x_slopes[:n])
            predictor = np.sum(ab_weights * nodes[:n])
            pc_direct = am_direct + steps[n - 1]**ALPHA * (predictor - x[n]) / gamma(2 + ALPHA)
            np.testing.assert_allclose([am2[n], pc[n]], [am_direct, pc_direct], rtol=0, atol=2e-13)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output CSV file")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["mesh", "inverse_H", "intervals", "am2_error", "pc_error", "am2_peak_time", "pc_peak_time"])
        for mesh in ("uniform", "halved"):
            for exponent in range(2, 7):
                inverse_h = 2**exponent
                nodes, am2, pc = discrete_solutions(mesh_indices(inverse_h, mesh))
                am_error, am_time, am_cell = weighted_error(nodes, am2)
                pc_error, pc_time, pc_cell = weighted_error(nodes, pc)
                check_direct(nodes, am2, pc, (am_cell, pc_cell))
                writer.writerow([mesh, inverse_h, len(nodes) - 1, am_error, pc_error, am_time, pc_time])


if __name__ == "__main__":
    main()
