"""Diodes with collisions, against the same diode without them, bulk formulas and measurements."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit

from quansport import MATERIALS, Diode, DiodeState, Layer, Material, algaas, chain
from quansport.constants import BOLTZMANN, CHARGE, HBAR, KINETIC

CUBIC = 1e21
GAAS = MATERIALS["GaAs"]


def small(**options) -> Diode:
    contact = [Layer(20, "InGaAs", 1e18), Layer(5, "InGaAs")]
    barrier = Layer(1.5, "AlAs")
    return Diode([*contact, barrier, Layer(4.5, "InGaAs"), barrier, *contact[::-1]], **options)


def uneven(voltage: float = 0.0, **options) -> DiodeState:
    layers = [
        Layer(20, "InGaAs", 1e18),
        Layer(8, "InGaAs"),
        Layer(1.5, "AlAs"),
        Layer(5.5, "InGaAs"),
        Layer(2.0, "InAlAs"),
        Layer(15, "InGaAs", 1e17),
        Layer(20, "InGaAs", 2e18),
    ]
    return Diode(layers).solve(voltage, **options)


@pytest.mark.parametrize("barriers", [1, 2])
def test_without_collisions_the_current_is_the_one_of_a_coherent_device(barriers):
    # The bands are parabolic here, and the emitter is flat enough to have no levels.
    plain = Material(0.0, 0.067, 1e6, 12.9)
    high = Material(0.25, 0.067, 1e6, 12.9)
    wall, well = Layer(3, high, 5e17), Layer(5, plain, 5e17)
    middle = [wall, well, wall] if barriers == 2 else [wall]
    contact = Layer(30, plain, 5e17)
    state = Diode([contact, *middle, contact], collisions=0, disorder=1e-7).solve(0.05)
    step = 0.1
    x = np.arange(0, state.x[-1], step)
    bottom = np.interp(x, state.x, state.potential - state._grid.band)
    edges = np.cumsum([0, 30, *([3, 5, 3] if barriers == 2 else [3])])
    for start, stop in zip(edges[1::2], edges[2::2], strict=True):
        bottom = bottom + 0.25 * ((x >= start) & (x < stop))
    expected = chain(bottom, step, mass=0.067).current_density(0, -0.05, 300, mass=0.067)
    assert state.current_density == pytest.approx(expected, rel=0.01)


def test_nothing_flows_without_a_voltage():
    state = uneven()
    assert abs(state.current_density) < 1e-9 * uneven(0.1).current_density


def test_a_diode_with_two_equal_sides_is_the_same_backwards():
    diode = small()
    forward, backward = diode.solve(0.2), diode.solve(-0.2)
    assert backward.current_density == pytest.approx(-forward.current_density, rel=5e-3)
    ends = forward.x[-1] + forward.x[0]
    mirrored = np.interp(ends - forward.x, backward.x, backward.density)
    assert mirrored == pytest.approx(forward.density, rel=0.02, abs=2e16)


@pytest.mark.parametrize("voltage", [0.0, 0.4])
def test_there_are_as_many_electrons_as_donors(voltage):
    state = uneven(voltage, tolerance=1e-6)
    grid = state._grid
    donors = (grid.doping * grid.width).sum() * CUBIC
    assert (state.density * grid.width).sum() == pytest.approx(donors, rel=1e-4)


def test_the_contacts_have_the_chemical_potential_of_the_bulk():
    thermal = BOLTZMANN * 300
    material = MATERIALS["InGaAs"]

    def excess(mu: float) -> float:
        def states(energy: float) -> float:
            over = energy / material.gap
            wave = np.sqrt(energy * (1 + over) * material.mass / KINETIC)
            slope = (1 + 2 * over) * material.mass / KINETIC
            return wave * slope / (2 * np.pi**2) * expit((mu - energy) / thermal)

        return quad(states, 0, mu + 30 * thermal, limit=200)[0] - 1e18 / CUBIC

    level = brentq(excess, 0.01, 1)
    # The collisions move some states to other energies.
    assert -small().solve().potential[2] == pytest.approx(level, abs=0.006)


def test_the_collisions_give_the_mobility():
    # Rate of a parabolic band, averaged as in the equation of Boltzmann.
    thermal = BOLTZMANN * 300
    phonons = 1 / np.expm1(GAAS.phonon / thermal)
    states = (GAAS.mass / KINETIC) ** 1.5 / (4 * np.pi**2)

    def rate(energy: float) -> float:
        lower = np.sqrt(max(energy - GAAS.phonon, 0))
        both = (phonons + 1) * lower + phonons * np.sqrt(energy + GAAS.phonon)
        return 2 * np.pi / HBAR * GAAS.coupling * states * both

    def weight(energy: float) -> float:
        return energy**1.5 * np.exp(-energy / thermal)

    edge = [GAAS.phonon]
    top = quad(lambda e: weight(e) / rate(e), 0, 1, points=edge, limit=200)[0]
    time = top / quad(weight, 0, 1)[0]
    assert CHARGE * time / (GAAS.mass * 9.1093837e-31) * 1e4 == pytest.approx(8500, rel=2e-3)


def test_the_rate_in_a_thick_layer_is_the_golden_rule():
    plain = Material(0.0, 0.067, 1e6, 12.9, mobility=8500)
    high = Material(0.25, 0.067, 1e6, 12.9)
    contact = Layer(80, plain, 1e17)
    state = Diode([contact, Layer(3, high), contact], disorder=1e-6).solve()
    first, states = state._states
    grid = state._grid
    rates = state.diode._collide(grid, states, 18)
    step = grid.phonon / 18
    energy = (first + np.arange(len(rates))) * step - state.potential[3]
    thermal = BOLTZMANN * 300
    phonons = 1 / np.expm1(plain.phonon / thermal)
    lower = np.sqrt(np.maximum(energy - plain.phonon, 0))
    golden = (phonons + 1) * lower + phonons * np.sqrt(np.maximum(energy + plain.phonon, 0))
    golden *= np.pi * plain.coupling * (plain.mass / KINETIC) ** 1.5 / (4 * np.pi**2)
    inside = (energy > 0.06) & (energy < 0.15)
    assert rates[inside, 3] == pytest.approx(golden[inside], rel=0.06)


def test_smaller_cells_give_the_same_current():
    coarse, fine = (small(cell=cell).solve(0.3).current_density for cell in (0.15, 0.05))
    assert coarse == pytest.approx(fine, rel=0.04)


def test_fast_electrons_are_not_reflected_by_the_cells():
    # With cells that are too long for the wave, the current had false peaks over 0.5 V.
    contact = [Layer(20, "InGaAs", 2e18), Layer(30, "InGaAs", 2e17), Layer(2, "InGaAs")]
    barrier, well = Layer(1.465, "AlAs"), Layer(4.4, "InGaAs")
    after = [Layer(2, "InGaAs"), Layer(80, "InGaAs", 2e17), Layer(20, "InGaAs", 5e18)]
    curve = Diode([*contact, barrier, well, barrier, *after]).sweep(np.arange(0, 1.05, 0.05))
    assert np.all(np.diff(curve.currents) > 0)


def test_the_result_does_not_depend_on_the_way():
    diode = small()
    direct = diode.solve(0.3)
    steps = diode.sweep([0, 0.1, 0.2, 0.3]).states[-1]
    assert direct.current_density == pytest.approx(steps.current_density, rel=5e-3)


def test_long_steps_find_the_same_peak():
    # The high current ends close to 0.66 V, and it is easy to lose it before.
    contact = [Layer(20, "InGaAs", 3e18), Layer(60, "InGaAs", 3e17), Layer(10, "InGaAs")]
    barrier = Layer(5 * 0.293, "AlAs")
    diode = Diode([*contact, barrier, Layer(19 * 0.293, "InGaAs"), barrier, *contact[::-1]])
    long = diode.sweep([0, 0.2, 0.4, 0.5, 0.55, 0.6, 0.65])
    short = diode.sweep(np.linspace(0.5, 0.65, 16)).states[-1]
    assert long.states[-1].current_density > long.states[-2].current_density
    assert long.states[-1].current_density == pytest.approx(short.current_density, rel=0.02)


def test_where_the_current_falls():
    # Most methods get lost there: a change of 0.02 V takes half of the current.
    contact = [Layer(20, "InGaAs", 3e18), Layer(25, "InGaAs", 3e17), Layer(2, "InGaAs")]
    wall = Layer(4 * 0.293, "AlAs")
    diode = Diode([*contact, wall, Layer(15 * 0.293, "InGaAs"), wall, *contact[::-1]])
    high = diode.sweep([0, 0.3, 0.6, 0.7, 0.76, 0.78]).states[-1]
    currents = []
    for voltage in np.linspace(0.79, 0.82, 7):
        state = diode._attempt(float(voltage), high, 1e-5, 60)
        assert state is not None
        currents.append(state.current_density)
    assert np.all(np.diff(currents) < 0)
    assert currents[-1] < 0.6 * currents[0]


def test_a_measured_diode():
    # Diode 1 of the benchmark: 60 kA/cm^2 at 0.69 V, and 11 in the valley.
    contact = [Layer(20, "InGaAs", 3e18), Layer(100, "InGaAs", 3e17), Layer(10, "InGaAs")]
    barrier = Layer(5 * 0.293, "AlAs")
    diode = Diode([*contact, barrier, Layer(19 * 0.293, "InGaAs"), barrier, *contact[::-1]])
    curve = diode.sweep(np.arange(0, 1.45, 0.1))
    assert curve.peak.current == pytest.approx(60e7, rel=0.25)
    assert curve.peak.voltage == pytest.approx(0.65, abs=0.1)
    assert curve.valley.current == pytest.approx(11e7, rel=0.2)


def test_two_wells_have_a_peak_where_their_levels_meet():
    alloy = algaas(0.33)
    diode = Diode(
        [
            Layer(20, "GaAs", 1e18),
            Layer(5, "GaAs"),
            Layer(2.5, alloy),
            Layer(6.5, "GaAs"),
            Layer(3.5, alloy),
            Layer(5, "GaAs"),
            Layer(2.5, alloy),
            Layer(5, "GaAs"),
            Layer(20, "GaAs", 1e18),
        ],
        temperature=100,
    )
    curve = diode.sweep(np.linspace(0, 0.3, 31))
    assert len(curve.states[0]._levels) == 2
    assert 0.03 < curve.peak.voltage < 0.25
    assert curve.peak.current > 1.5 * curve.valley.current
    # Electrons go out of the wells in the other direction too, but with the levels apart.
    backward = diode.solve(-curve.peak.voltage)
    assert curve.peak.current > 2 * abs(backward.current_density)


def test_a_curve_without_a_peak():
    contact = Layer(20, "GaAs", 1e18)
    curve = Diode([contact, Layer(3, algaas(0.3)), contact]).sweep([0, 0.05, 0.1])
    assert np.all(np.diff(curve.currents) > 0)
    with pytest.raises(ValueError, match="never goes down"):
        _ = curve.peak


def test_alloys():
    assert algaas(0).band == pytest.approx(0)
    assert algaas(0).gap == pytest.approx(GAAS.gap)
    assert algaas(0.45).band > algaas(0.3).band > 0.2
    with pytest.raises(ValueError, match="aluminium"):
        algaas(0.6)


def test_few_steps_are_an_error():
    with pytest.raises(RuntimeError, match="no solution"):
        small().solve(0.1, iterations=1, tolerance=1e-9)


def test_wrong_layers():
    contact = Layer(20, "GaAs", 1e18)
    barrier = Layer(3, algaas(0.3))
    with pytest.raises(ValueError, match="unknown material"):
        Layer(3, "gold")
    with pytest.raises(ValueError, match="thickness"):
        Layer(0, "GaAs")
    with pytest.raises(ValueError, match="positive"):
        Material(0, -1, 1, 10)
    with pytest.raises(ValueError, match="a barrier"):
        Diode([contact, contact, contact])
    with pytest.raises(ValueError, match="same material"):
        Diode([contact, barrier, Layer(20, "InAlAs", 1e18)])
    with pytest.raises(ValueError, match="need doping"):
        Diode([contact, barrier, Layer(20, "GaAs")])
    with pytest.raises(ValueError, match="20 K"):
        Diode([contact, barrier, contact], temperature=4)
    with pytest.raises(ValueError, match="positive"):
        Diode([contact, barrier, contact], disorder=0)
