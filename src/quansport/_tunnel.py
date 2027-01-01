"""Compiled Green's functions of a stack of layers, one energy and one wavevector at a time.

Everything is in cells of different widths. The matrix of the cells is tridiagonal: ``-hops``
between two neighbours and ``diagonal`` in each one. Its inverse comes from two sweeps. ``ahead``
has the surface Green's function of everything up to each cell, and ``back`` the one of
everything from it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

Array = NDArray[Any]


@njit(cache=True)
def _mirror(x: complex, hop: float) -> complex:
    """Self-energy of a contact without an end."""
    result: complex = hop * (x - np.sqrt(x - 1) * np.sqrt(x + 1))
    return result


@njit(cache=True)
def _kinetic(energy: float, band: Array, kinetic: Array, gap: Array, width: Array) -> Any:
    """Kinetic constant of each cell at this energy, and the hops between cells."""
    count = len(band)
    inside = np.empty(count)
    hops = np.empty(count + 1)
    for i in range(count):
        # The mass grows with the energy (two bands). Deep in the gap it stays as in the middle.
        inside[i] = kinetic[i] / max(1 + (energy - band[i]) / gap[i], 0.5)
    hops[0] = inside[0] / width[0]
    hops[count] = inside[-1] / width[-1]
    for i in range(1, count):
        hops[i] = 2 / (width[i - 1] / inside[i - 1] + width[i] / inside[i])
    return inside, hops


@njit(cache=True)
def _sweep(
    energy: float,
    square: complex,
    rate: Array,
    band: Array,
    width: Array,
    inside: Array,
    hops: Array,
    diagonal: Array,
    ahead: Array,
    back: Array,
) -> Any:
    """Fill the diagonal and the two surface functions. Return the self-energies of the ends."""
    last = len(band) - 1
    for i in range(last + 1):
        level = energy + 1j * rate[i] - band[i] - inside[i] * square
        diagonal[i] = level * width[i] - hops[i] - hops[i + 1]
    left = _mirror((diagonal[0] + hops[1] - hops[0]) / (2 * hops[0]), hops[0])
    end = hops[last + 1]
    right = _mirror((diagonal[last] + hops[last] - end) / (2 * end), end)
    ahead[0] = 1 / (diagonal[0] - left)
    for i in range(1, last + 1):
        ahead[i] = 1 / (diagonal[i] - hops[i] ** 2 * ahead[i - 1])
    back[last] = 1 / (diagonal[last] - right)
    for i in range(last - 1, -1, -1):
        back[i] = 1 / (diagonal[i] - hops[i + 1] ** 2 * back[i + 1])
    return left, right


@njit(cache=True)
def _own(i: int, left: complex, right: complex, hops: Array, diagonal: Array, sides: Any) -> Any:
    """Green's function of a cell with itself."""
    ahead, back = sides
    before = hops[i] ** 2 * ahead[i - 1] if i > 0 else left
    after = hops[i + 1] ** 2 * back[i + 1] if i < len(diagonal) - 1 else right
    return 1 / (diagonal[i] - before - after)


@njit(parallel=True, cache=True)
def states(
    energies: Array,
    reach: Array,
    nodes: Array,
    weights: Array,
    rate: Array,
    band: Array,
    kinetic: Array,
    gap: Array,
    width: Array,
) -> Array:
    """Density of states of each cell for one spin, over all the motions along the layers.

    The integral over the square of the wavevector goes through complex values, where the
    Green's function has no peaks. ``nodes`` go from 0 to 1, and ``reach`` is the last square.
    """
    count = len(band)
    result = np.zeros((len(energies), count))
    for k in prange(len(energies)):
        inside, hops = _kinetic(energies[k], band, kinetic, gap, width)
        diagonal = np.empty(count, np.complex128)
        ahead = np.empty(count, np.complex128)
        back = np.empty(count, np.complex128)
        for node, weight in zip(nodes, weights):  # noqa: B905
            left, right = _sweep(
                energies[k], reach[k] * node, rate[k], band, width, inside, hops, diagonal,
                ahead, back,
            )  # fmt: skip
            for i in range(count):
                green = _own(i, left, right, hops, diagonal, (ahead, back))
                result[k, i] -= (reach[k] * weight * green).imag / (4 * np.pi**2)
    return np.maximum(result, 0)


@njit(parallel=True, cache=True)
def exchange(
    energies: Array,
    squares: Array,
    weights: Array,
    rate: Array,
    band: Array,
    kinetic: Array,
    gap: Array,
    width: Array,
    wells: Array,
) -> Any:
    """Crossings between the baths, and the states that each bath fills.

    The baths are the left contact, each well, and the right contact. ``wells`` has the first
    and the last cell of each well. The first bath ends before ``start`` and the last one begins
    after ``stop``, the limits of the barriers.
    """
    count = len(band)
    start, stop = wells[0, 0], wells[-1, 1]
    limits = wells[1:-1]
    baths = len(limits) + 2
    size = stop - start + 1
    crossing = np.zeros((len(energies), baths, baths))
    filled = np.zeros((len(energies), baths, size))
    for k in prange(len(energies)):
        inside, hops = _kinetic(energies[k], band, kinetic, gap, width)
        diagonal = np.empty(count, np.complex128)
        ahead = np.empty(count, np.complex128)
        back = np.empty(count, np.complex128)
        reached = np.empty((baths, size))
        loss = np.empty(baths)
        for square, weight in zip(squares, weights):  # noqa: B905
            left, right = _sweep(
                energies[k], square, rate[k], band, width, inside, hops, diagonal, ahead, back
            )
            sides = (ahead, back)
            reached[:] = 0
            loss[0] = -2 * hops[start] ** 2 * ahead[start - 1].imag
            loss[-1] = -2 * hops[stop + 1] ** 2 * back[stop + 1].imag
            for b in range(baths):
                # Waves from all the cells of the bath, at its two ends.
                first, last = start, stop
                if b == 0:
                    last = start
                    green = _own(start, left, right, hops, diagonal, sides)
                    reached[b, 0] = loss[0] * abs(green) ** 2
                elif b == baths - 1:
                    first = stop
                    green = _own(stop, left, right, hops, diagonal, sides)
                    reached[b, size - 1] = loss[-1] * abs(green) ** 2
                else:
                    first, last = limits[b - 1]
                    wave = abs(_own(last, left, right, hops, diagonal, sides)) ** 2
                    total = 0.0
                    for i in range(last, first - 1, -1):
                        total += 2 * rate[k, i] * width[i] * wave
                        wave *= abs(hops[i] * ahead[i - 1]) ** 2
                    reached[b, last - start] = total
                    wave = abs(_own(first, left, right, hops, diagonal, sides)) ** 2
                    total = 0.0
                    for i in range(first, last + 1):
                        total += 2 * rate[k, i] * width[i] * wave
                        wave *= abs(hops[i + 1] * back[i + 1]) ** 2
                    reached[b, first - start] = total
                for i in range(last + 1, stop + 1):
                    reached[b, i - start] = reached[b, i - 1 - start] * abs(hops[i] * back[i]) ** 2
                for i in range(first - 1, start - 1, -1):
                    reached[b, i - start] = (
                        reached[b, i + 1 - start] * abs(hops[i + 1] * ahead[i]) ** 2
                    )
            for b in range(baths):
                crossing[k, b, 0] += weight * loss[0] * reached[b, 0]
                crossing[k, b, baths - 1] += weight * loss[-1] * reached[b, size - 1]
                for c in range(1, baths - 1):
                    if c != b:
                        for i in range(limits[c - 1, 0], limits[c - 1, 1] + 1):
                            crossing[k, b, c] += (
                                weight * 2 * rate[k, i] * width[i] * reached[b, i - start]
                            )
            # Inside a well, what the others do not fill is its own.
            for c in range(1, baths - 1):
                for i in range(limits[c - 1, 0], limits[c - 1, 1] + 1):
                    own = -2 * _own(i, left, right, hops, diagonal, sides).imag
                    for b in range(baths):
                        if b != c:
                            own -= reached[b, i - start]
                    reached[c, i - start] = max(own, 0.0)
            filled[k] += weight * reached
    return crossing, filled
