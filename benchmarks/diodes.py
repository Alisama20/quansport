"""Diodes that other people made and measured, from their layers and nothing else.

Two families. Three of InGaAs and AlAs for terahertz oscillators, at 300 K [1]. And seven of GaAs
and AlGaAs with two wells, at many temperatures [2, 3]. No number of the simulation is fitted:
the strength of the collisions comes from the mobility of the pure materials.

References: [1] D. Cimbri et al., IEEE Transactions on Electron Devices 69, 4638 (2022), and the
thesis of D. Cimbri, University of Glasgow (2023). [2] C. P. Allford et al., Semiconductor Science
and Technology 30, 105035 (2015). [3] Their data, doi.org/10.17035/d.2015.100109 (CC BY 4.0).

All of it takes some five minutes with 16 threads. ``--fast`` only does one diode of each family.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from quansport import Curve, Diode, Layer, algaas

Array = NDArray[np.float64]
HERE = Path(__file__).parent
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
COLORS = BLUE, ORANGE, GREEN
CONTACTS = 26e-12  # resistance of the two contacts [ohm m^2], measured in [1]

# Layers before and after the barriers: thickness [nm] and doping [1/cm^3]. Thickness of each
# barrier and of the well, in atomic layers. Peak and valley: kA/cm^2 and V.
INDIUM = {
    "1": ([(20, 3e18), (100, 3e17), (10, 0)], [(10, 0), (100, 3e17), (20, 3e18)], 19),
    "2": ([(20, 3e18), (100, 3e17), (5, 0)], [(25, 0), (100, 3e17), (20, 3e18)], 19),
    "3": ([(20, 2e18), (50, 2e17), (2, 0)], [(2, 0), (150, 2e17), (20, 5e19)], 15),
}
MEASURED = {
    "1": (60, 0.69, 11, 1.32),
    "2": (108, 0.86, 22, 1.50),
    "3": (195, 1.36, 57, 2.55),
}

# Atomic layers of the two wells, voltage where their levels meet, and activation energy of the
# peak [meV]: measured, and from the theory of [2].
GALLIUM = {
    "755": (23.8, 23.1, 0.010, 30.5, 25.2),
    "757": (24.9, 23.3, 0.022, 26.2, 18.4),
    "760": (23.3, 21.1, 0.036, 26.2, 18.4),
    "761": (23.8, 20.3, 0.058, 18.5, 10.0),
    "762": (24.4, 18.4, 0.108, 6.6, -4.8),
    "788": (22.6, 16.0, 0.148, 1.1, -6.6),
    "787": (23.0, 16.0, 0.154, -0.5, -7.3),
}


def indium(name: str) -> Diode:
    """One of the diodes for oscillators."""
    before, after, well = INDIUM[name]
    barrier = Layer(5 * 0.293, "AlAs")
    return Diode(
        [
            *(Layer(size, "InGaAs", doping) for size, doping in before),
            barrier,
            Layer(well * 0.293, "InGaAs"),
            barrier,
            *(Layer(size, "InGaAs", doping) for size, doping in after),
        ]
    )


def gallium(name: str, temperature: float, extra: float = 0.0) -> Diode:
    """One of the diodes with two wells. ``extra`` makes each barrier thicker [nm]."""
    first, second = (layers * 0.2833 for layers in GALLIUM[name][:2])
    alloy = algaas(0.33)
    return Diode(
        [
            Layer(20, "GaAs", 7e18),
            Layer(10, "GaAs", 3e17),
            Layer(10, "GaAs"),
            Layer(4.5 + extra, alloy),
            Layer(first, "GaAs"),
            Layer(5.4 + extra, alloy),
            Layer(second, "GaAs"),
            Layer(4.5 + extra, alloy),
            Layer(20, "GaAs"),
            Layer(1, "GaAs", 5e19),
            Layer(20, "GaAs", 7e18),
        ],
        temperature=temperature,
    )


def summit(name: str, temperature: float, extra: float = 0.0) -> tuple[float, float]:
    """Voltage and current [A/cm^2] of the first large peak."""
    last = 1.2 * GALLIUM[name][2] + 0.02
    curve = gallium(name, temperature, extra).sweep(np.linspace(0, last, 16))
    top = int(np.argmax(curve.currents[:-1]))
    return float(curve.voltages[top]), float(curve.currents[top] / 1e4)


def against_temperature(job: tuple[str, Array]) -> Array:
    """Peaks of a diode at several temperatures, in another process."""
    name, temperatures = job
    return np.array([summit(name, float(t)) for t in temperatures])


def activation(temperatures: Array, currents: Array) -> float:
    """Slope of the logarithm of the current against 1/T [meV]."""
    return float(-np.polyfit(1 / temperatures, np.log(currents), 1)[0] * 0.08617)


def read() -> dict[str, Array]:
    """Measured peaks of [3]: temperature [K] and current [A/cm^2]."""
    with (HERE / "data" / "peaks.csv").open() as file:
        rows = list(csv.DictReader(file))
    return {
        name: np.array(
            [
                (float(r["temperature_K"]), float(r["peak_A_cm2"]))
                for r in rows
                if r["diode"] == name
            ]
        )
        for name in GALLIUM
    }


def oscillators(names: list[str]) -> dict[str, tuple[Curve, Array]]:
    """Calculate the three curves and print their peaks and valleys."""
    print("InGaAs at 300 K: peak and valley [kA/cm2, V], calculated / measured")
    curves = {}
    for name in names:
        peak, at, valley, end = MEASURED[name]
        begin = time.perf_counter()
        near = np.arange(0, at + 0.15, 0.05)
        curve = indium(name).sweep([*near, *np.arange(near[-1] + 0.1, end + 0.4, 0.1)])
        each = (time.perf_counter() - begin) / len(curve.states)
        outside = curve.voltages + CONTACTS * curve.currents
        top, low = curve.peak, curve.valley
        drop = [CONTACTS * point.current for point in (top, low)]
        print(
            f"  {name}: {top.current / 1e7:.0f} / {peak} at {top.voltage + drop[0]:.2f} / {at},  "
            f"{low.current / 1e7:.0f} / {valley} at {low.voltage + drop[1]:.2f} / {end},  "
            f"{each:.2f} s for each voltage"
        )
        curves[name] = curve, outside
    return curves


def wells(names: list[str]) -> tuple[dict[str, float], dict[str, Array], dict[str, Array]]:
    """Calculate the peaks of the diodes with two wells against the temperature."""
    measured, meeting, calculated = read(), {}, {}
    jobs = {}
    for name in names:
        known = measured[name]
        low, high = (known[0, 0], known[-1, 0]) if len(known) else (85, 160)
        jobs[name] = np.array([low, 121, (121 + high) / 2, high])
    os.environ["NUMBA_NUM_THREADS"] = "2"  # for the other processes
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        peaks = dict(zip(jobs, pool.map(against_temperature, jobs.items()), strict=True))
    print("GaAs: voltage of the peak [V], its current at 121 K [A/cm2], activation energy [meV]")
    wrong, theirs = [], []
    for name in names:
        _, _, voltage, energy, theory = GALLIUM[name]
        known, temperatures, points = measured[name], jobs[name], peaks[name]
        meeting[name] = points[1, 0]
        calculated[name] = np.column_stack([temperatures, points[:, 1]])
        mine = activation(temperatures, points[:, 1])
        wrong.append(mine - energy)
        theirs.append(theory - energy)
        current = np.interp(121, *known.T) if len(known) else np.nan
        print(
            f"  {name}: {points[1, 0]:.3f} / {voltage},  {points[1, 1]:.0f} / {current:.0f},  "
            f"{mine:.1f} / {energy} (their theory {theory})"
        )
    print(f"mean error of the energy: {np.abs(wrong).mean():.1f} meV,", end=" ")
    print(f"their theory {np.abs(theirs).mean():.1f} meV")
    return meeting, calculated, measured


def main() -> None:
    """Run both families and draw them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="one diode of each family")
    if parser.parse_args().fast:
        oscillators(["1"])
        wells(["761"])
        return
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    for color, (name, (curve, outside)) in zip(
        COLORS, oscillators(list(MEASURED)).items(), strict=True
    ):
        axes[0].plot(outside, curve.currents / 1e7, color=color, label=f"diode {name}")
        peak, at, valley, end = MEASURED[name]
        axes[0].plot([at, end], [peak, valley], "o", color=color, markeredgecolor="white", ms=9)
    axes[0].plot([], [], "o", color="gray", label="measured peak and valley")
    axes[0].set(
        xlabel="Voltage (V)",
        ylabel="Current (kA/cm²)",
        ylim=(0, None),
        title="InGaAs and AlAs, 300 K",
    )
    axes[0].legend(frameon=False, loc="upper left")

    meeting, calculated, measured = wells(list(GALLIUM))
    thicker = summit("760", 121, 0.2833)[1] / calculated["760"][1, 1]
    print(f"one atomic layer more in each barrier of 760: the current times {thicker:.2f}")
    known = [1e3 * values[2] for values in GALLIUM.values()]
    axes[1].plot([0, 170], [0, 170], color="gray", lw=1)
    axes[1].plot(known, [1e3 * v for v in meeting.values()], "o", color=BLUE, ms=8)
    axes[1].set(
        xlabel="Measured voltage of the peak (mV)",
        ylabel="Calculated (mV)",
        title="Seven diodes of GaAs, 121 K",
    )
    for color, name in zip(COLORS, ("755", "761", "762"), strict=True):
        for points, style in ((measured[name][::4], "o"), (calculated[name], "-")):
            at = np.interp(121, *points.T)
            axes[2].semilogy(1e3 / points[:, 0], points[:, 1] / at, style, color=color, ms=6)
        axes[2].plot([], [], "-", color=color, label=f"wells of {GALLIUM[name][0]} and "
                     f"{GALLIUM[name][1]} layers")  # fmt: skip
    axes[2].plot([], [], "o", color="gray", label="measured")
    axes[2].set(
        xlabel="1000 / temperature (1/K)",
        ylabel="Current of the peak, over the one at 121 K",
        title="The same diodes against the temperature",
    )
    axes[2].legend(frameon=False)
    figure.savefig(HERE.parent / "docs" / "images" / "measured_diodes.png", dpi=150)


if __name__ == "__main__":
    main()
