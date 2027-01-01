"""Barriers of a terahertz oscillator, and the power that it can give.

Where the current goes down with the voltage, a diode gives power instead of taking it. With an
antenna of a few micrometres it is a source of terahertz waves. The most that it can give is
3/16 of the fall of the current times the distance between the peak and the valley.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quansport import Diode, Layer

IMAGES = Path(__file__).parent.parent / "docs" / "images"
ATOMIC = 0.293  # thickness of an atomic layer on indium phosphide [nm]
COLORS = "#2a78d6", "#eb6834", "#1baf7a"


def make(barrier: int) -> Diode:
    """Diode with a well of 15 atomic layers and barriers of a few of them."""
    contact = [Layer(20, "InGaAs", 3e18), Layer(25, "InGaAs", 3e17), Layer(2, "InGaAs")]
    wall = Layer(barrier * ATOMIC, "AlAs")
    return Diode([*contact, wall, Layer(15 * ATOMIC, "InGaAs"), wall, *contact[::-1]])


def main():
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplot_mosaic(
        [["chart", "bands"], ["chart", "charge"]], figsize=(11, 4.6), layout="constrained"
    )
    chart, bands, charge = axes["chart"], axes["bands"], axes["charge"]
    for barrier, color in zip((4, 5, 6), COLORS, strict=True):
        curve = make(barrier).sweep(np.arange(0, 1.3, 0.05))
        peak, valley = curve.peak, curve.valley
        power = 3 / 16 * (peak.current - valley.current) * (valley.voltage - peak.voltage)
        print(
            f"barriers of {barrier} layers: peak {peak.current / 1e7:.0f} kA/cm2 at "
            f"{peak.voltage:.2f} V, {peak.current / valley.current:.1f} times the valley, "
            f"up to {power / 1e9:.2f} mW for each square micrometre"
        )
        chart.plot(curve.voltages, curve.currents / 1e7, color=color, label=f"{barrier} layers")
        if barrier == 5:
            state = next(s for s in curve.states if s.voltage == peak.voltage)
            bands.plot(state.x, state.potential, color=color)
            charge.fill_between(state.x, state.density / 1e18, color=color, alpha=0.4, lw=0)
    chart.set(xlabel="Voltage (V)", ylabel="Current (kA/cm²)", ylim=(0, None))
    chart.legend(title="Each barrier", frameon=False)
    bands.set(ylabel="Band (eV)", title="5 layers, at the peak", xticklabels=[])
    charge.set(xlabel="Position (nm)", ylabel="Electrons (10¹⁸ cm⁻³)", ylim=(0, None))
    figure.savefig(IMAGES / "oscillator.png", dpi=150)


if __name__ == "__main__":
    main()
