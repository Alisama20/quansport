"""Tunnel diodes from their layers, with the collisions of the electrons."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded

from quansport import _tunnel
from quansport._integrate import Array
from quansport.constants import BOLTZMANN, CHARGE, HBAR, KINETIC, VACUUM

__all__ = ["MATERIALS", "Curve", "Diode", "DiodeState", "Layer", "Material", "Point", "algaas"]

CUBIC = 1e21  # cubic nanometres in a cubic centimetre
MASS = 9.1093837e-31  # of the electron [kg]
STEP = 2e-3  # largest distance between energies [eV]
REACH = 11.0  # energies over the chemical potential, in units of k T


@dataclass(frozen=True)
class Material:
    """What the diode needs to know about a semiconductor.

    Parameters
    ----------
    band
        Bottom of the conduction band, from any origin that is the same for all the layers [eV].
    mass
        Effective mass at the bottom of the band, over the one of the electron.
    gap
        Distance to the valence band [eV]. The mass grows with the energy over it.
    permittivity
        Relative permittivity.
    mobility
        Mobility of the pure material at 300 K [cm^2/Vs]. It gives the strength of the collisions
        with the phonons. Without it, as in a barrier, there are none.
    phonon
        Energy of the optical phonons [eV].
    """

    band: float
    mass: float
    gap: float
    permittivity: float
    mobility: float | None = None
    phonon: float = 0.036

    def __post_init__(self) -> None:
        if min(self.mass, self.gap, self.permittivity, self.phonon, self.mobility or 1) <= 0:
            raise ValueError("mass, gap, permittivity, mobility and phonon must be positive")

    @cached_property
    def coupling(self) -> float:
        """Strength of the collisions with the phonons [eV^2 nm^3].

        With it, the electrons of a thick layer have the mobility of the material at 300 K.
        """
        if self.mobility is None:
            return 0.0
        thermal = BOLTZMANN * 300
        phonons = 1 / np.expm1(self.phonon / thermal)
        energies = np.linspace(0, 25 * thermal, 5001)[1:]
        lower = np.sqrt(np.maximum(energies - self.phonon, 0))
        rates = (phonons + 1) * lower + phonons * np.sqrt(energies + self.phonon)
        rates *= 2 * np.pi / HBAR * (self.mass / KINETIC) ** 1.5 / (4 * np.pi**2)
        weights = energies**1.5 * np.exp(-energies / thermal)
        time = self.mobility * 1e-4 * self.mass * MASS / CHARGE
        return float((weights / rates).sum() / weights.sum() / time)


def algaas(aluminium: float) -> Material:
    """Make the alloy of gallium arsenide with some aluminium, for the barriers.

    Parameters
    ----------
    aluminium
        Part of the gallium that is aluminium, from 0 to 0.45 [1]_.

    References
    ----------
    .. [1] I. Vurgaftman, J. R. Meyer and L. R. Ram-Mohan, "Band parameters for III-V compound
       semiconductors and their alloys", Journal of Applied Physics 89, 5815 (2001).

    Examples
    --------
    >>> from quansport import algaas
    >>> round(algaas(0.33).band, 2)
    0.28
    """
    x = aluminium
    if not 0 <= x <= 0.45:
        raise ValueError("aluminium must be between 0 and 0.45")
    gap = 1.422 * (1 - x) + 3.003 * x - x * (1 - x) * (1.310 * x - 0.127)
    return Material(gap - 1.422 - 0.53 * x, 0.067 + 0.083 * x, gap, 12.9 - 2.84 * x)


MATERIALS = {
    "GaAs": Material(0.0, 0.067, 1.422, 12.9, mobility=8500),
    "InGaAs": Material(0.0, 0.041, 0.737, 13.9, mobility=12000, phonon=0.034),
    "InAlAs": Material(0.52, 0.075, 1.45, 12.5),
    "AlAs": Material(1.29, 0.15, 2.66, 10.06),
}
"""Materials with a name. All but GaAs are for layers on indium phosphide: In0.53Ga0.47As,
In0.52Al0.48As, and AlAs that is stretched to fit."""


@dataclass(frozen=True)
class Layer:
    """One layer of a diode.

    Parameters
    ----------
    thickness
        Thickness [nm].
    material
        A material, or a name of `MATERIALS`.
    doping
        Donors that gave their electron [1/cm^3].
    """

    thickness: float
    material: str | Material
    doping: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.material, str):
            if self.material not in MATERIALS:
                raise ValueError(f"unknown material; the names are {', '.join(MATERIALS)}")
            object.__setattr__(self, "material", MATERIALS[self.material])
        if self.thickness <= 0 or self.doping < 0:
            raise ValueError("the thickness must be positive, and the doping not negative")


class Point(NamedTuple):
    """One point of a curve."""

    voltage: float
    """Voltage [V]."""
    current: float
    """Current [A/m^2]."""


@dataclass(frozen=True)
class Curve:
    """Current of a diode at several voltages.

    Attributes
    ----------
    states
        Result for each voltage.
    """

    states: tuple[DiodeState, ...] = field(repr=False)

    @property
    def voltages(self) -> Array:
        """Voltages [V]."""
        return np.array([state.voltage for state in self.states])

    @property
    def currents(self) -> Array:
        """Currents [A/m^2]."""
        return np.array([state.current_density for state in self.states])

    @property
    def peak(self) -> Point:
        """Highest current before one that goes down."""
        currents = self.currents
        inside = currents[1:-1]
        tops = np.flatnonzero((inside > currents[:-2]) & (inside >= currents[2:])) + 1
        if not len(tops):
            raise ValueError("the current never goes down at these voltages")
        best = tops[np.argmax(currents[tops])]
        return Point(float(self.voltages[best]), float(currents[best]))

    @property
    def valley(self) -> Point:
        """Lowest current after the peak."""
        currents = np.where(self.voltages > self.peak.voltage, self.currents, np.inf)
        lowest = np.argmin(currents)
        return Point(float(self.voltages[lowest]), float(currents[lowest]))


@dataclass(frozen=True)
class Diode:
    """Layers of semiconductors with one barrier or more.

    The electrons are waves that cross the barriers, feel the charge of all the others, and
    collide with the phonons of the crystal. The strength of the collisions comes from the
    mobility of each material, so there is nothing to fit.

    Parameters
    ----------
    layers
        From the left contact to the right one. The first and the last one have no end.
    temperature
        Temperature [K]. The materials keep their values of 300 K.
    collisions
        Factor for the strength of the collisions. With 0 there are almost none.
    disorder
        Strength of the collisions that do not change the energy, with the alloy and the steps of
        the layers [eV^2 nm^3]. By default, the one of the alloy InGaAs. The program needs it to
        be above zero, since a level without a width is too narrow.
    cell
        Largest thickness of the cells in the barriers and the wells [nm].

    Examples
    --------
    >>> from quansport import Diode, Layer
    >>> contact = [Layer(20, "InGaAs", 1e18), Layer(5, "InGaAs")]
    >>> barrier, well = Layer(1.5, "AlAs"), Layer(4.5, "InGaAs")
    >>> diode = Diode([*contact, barrier, well, barrier, *contact[::-1]])
    >>> curve = diode.sweep([0.0, 0.2, 0.4, 0.6, 0.8])
    >>> curve.peak.voltage
    0.6
    """

    layers: Sequence[Layer]
    temperature: float = 300.0
    collisions: float = 1.0
    disorder: float = 0.005
    cell: float = 0.15

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(self.layers))
        if self.temperature < 20:
            raise ValueError("the temperature must be 20 K or more")
        if self.collisions < 0 or self.disorder <= 0 or self.cell <= 0:
            raise ValueError("collisions, disorder and cell must be positive")
        height = [_material(layer).band for layer in self.layers]
        if len(height) < 3 or height[0] != height[-1] or not self._barriers:
            raise ValueError("the diode needs a barrier, and contacts of the same material")
        if min(self.layers[0].doping, self.layers[-1].doping) <= 0:
            raise ValueError("the contacts need doping")

    @cached_property
    def _barriers(self) -> list[int]:
        """Layers that are barriers."""
        floor = _material(self.layers[0]).band
        high = [k for k, v in enumerate(self.layers) if _material(v).band > floor + 0.05]
        inside = high and high[0] > 0 and high[-1] < len(self.layers) - 1
        return high if inside else []

    @cached_property
    def _grids(self) -> dict[int, _Grid]:
        """Cells for each quarter of a volt."""
        return {}

    def _grid(self, voltage: float) -> _Grid:
        """Cells for a voltage. Fast electrons have short waves and need thinner ones."""
        level = int(np.ceil(abs(voltage) / 0.25 - 1e-9))
        if level not in self._grids:
            self._grids[level] = _Grid.of(self, 0.25 * level + 0.3)
        return self._grids[level]

    def solve(
        self,
        voltage: float = 0.0,
        start: DiodeState | None = None,
        *,
        tolerance: float = 1e-5,
        iterations: int = 200,
    ) -> DiodeState:
        """Find the potential, the charge and the current.

        Parameters
        ----------
        voltage
            Voltage of the right contact [V]. The electrons go to the right if it is positive.
        start
            Result for a voltage close to this one. Without it, the program goes there in steps
            from zero. If there are two solutions, it also chooses the closest one.
        tolerance
            Largest change of the potential in the last step [eV].
        iterations
            Largest number of steps.
        """
        if start is None:
            start = self._attempt(0.0, None, tolerance, iterations)
        state = self._attempt(voltage, start, tolerance, iterations)
        parts = 2
        while state is None and parts <= 64:
            # Too far from the start: go there in steps.
            state = start
            first = start.voltage if start is not None else 0.0
            for part in np.linspace(first, voltage, parts + 1)[1:]:
                state = self._attempt(float(part), state, tolerance, iterations)
                if state is None:
                    break
            parts *= 2
        if state is None:
            raise RuntimeError(f"no solution after {iterations} steps")
        return state

    def sweep(self, voltages: Iterable[float], **options: Any) -> Curve:
        """Solve for several voltages, each one from the result of the one before.

        After the peak there can be two solutions for the same voltage. The result is then the
        one of a real diode whose voltage goes up slowly, which stays in the high current while
        it exists. If the voltages go down, it is the other one.

        Parameters
        ----------
        voltages
            Voltages of the right contact [V].
        options
            Options of `solve`.
        """
        states: list[DiodeState] = []
        for voltage in voltages:
            last = states[-1] if states else None
            state = self.solve(float(voltage), last, **options)
            if last is not None and _passes_the_peak(states[-2:], state):
                # A long step can lose the high current too early.
                for part in np.linspace(last.voltage, state.voltage, 6)[1:]:
                    last = self.solve(float(part), last, **options)
                state = last
            states.append(state)
        return Curve(tuple(states))

    def _attempt(
        self, voltage: float, start: DiodeState | None, tolerance: float, iterations: int
    ) -> DiodeState | None:
        """Repeat the charge and the potential until they agree."""
        grid = self._grid(voltage)
        if start is None:
            potential = grid.neutral(self.temperature)
            states, levels = None, np.zeros(len(grid.wells) - 2)
        else:
            drop = voltage - start.voltage
            inside = (grid.x - grid.x[grid.start]) / (grid.x[grid.stop] - grid.x[grid.start])
            potential = grid.band - drop * np.clip(inside, 0, 1)
            potential += np.interp(grid.x, start.x, start.potential - start._grid.band)
            lowest, old = start._states
            near = np.minimum(np.searchsorted(start.x, grid.x), len(start.x) - 1)
            states, levels = (lowest, old[:, near]), start._levels - drop / 2
        # Far from the end, the collisions follow the states of the last step. Close to it they
        # wait until the potential is ready, because the mixing does not know that they change.
        waiting, fresh = False, True
        moves: list[Array] = []
        results: list[Array] = []
        weight, last, stuck = 1.0, None, 0
        for _ in range(iterations):
            state = self._electrons(voltage, potential, states, levels)
            levels = state._levels
            result = grid.poisson(potential, state.density / CUBIC, state._answer)
            move = result - potential
            change = float(np.abs(move).max())
            if not np.isfinite(change) or change > 2:
                return None
            if change < tolerance and fresh:
                return state
            potential = result
            if states is None or not waiting or change > 0.02:
                states, moves, results = state._states, [], []
                waiting, fresh, last, weight = change < 2e-3, True, None, 1.0
                continue
            fresh = change < tolerance
            if fresh:
                # Near the end of a solution each change calls for the opposite one. The weight
                # of Aitken stops that.
                wrong = state._states[1] - states[1]
                if last is not None:
                    turn = wrong - last
                    weight *= -float(np.vdot(last, turn) / np.vdot(turn, turn))
                    weight = min(max(weight, 0.1), 1.0)
                states, last = (states[0], states[1] + weight * wrong), wrong
                moves, results, stuck = [], [], 0
                continue
            stuck += 1
            if stuck == 30:
                # Where a solution has just stopped to exist, the mixing stays around its place.
                # A push in the direction of the last move takes it to the other solution.
                potential = result + move * (0.01 / change)
                waiting, stuck = False, 0
                continue
            moves, results = [*moves[-5:], move], [*results[-5:], result]
            if len(moves) > 1:
                mixed = np.linalg.lstsq(np.diff(moves, axis=0).T, move, rcond=1e-8)[0]
                potential = result - mixed @ np.diff(results, axis=0)
        return None

    def _collide(self, grid: _Grid, states: Array, shift: int) -> Array:
        """Half the rate of collisions [eV], for phonons of ``shift`` steps of energy."""
        phonons = 1 / np.expm1(grid.phonon / (BOLTZMANN * self.temperature))
        # Lose a phonon or take one. Above the last energy the states do not change much.
        down = np.zeros_like(states)
        down[shift:] = states[:-shift]
        up = states[np.minimum(np.arange(len(states)) + shift, len(states) - 1)]
        loss = grid.coupling * ((phonons + 1) * down + phonons * up)
        rate = np.pi * (loss * self.collisions + self.disorder * (grid.coupling > 0) * states)
        return np.asarray(np.maximum(rate, 1e-7))

    def _electrons(
        self,
        voltage: float,
        potential: Array,
        before: tuple[int, Array] | None,
        levels: Array,
    ) -> DiodeState:
        """Charge and current for a potential, with the collisions of the states before."""
        grid = self._grid(voltage)
        thermal = BOLTZMANN * self.temperature
        shift = int(np.ceil(grid.phonon / min(STEP, thermal / 8)))
        step = grid.phonon / shift
        contacts = 0.0, -voltage
        bottom = int(np.floor((potential.min() - 0.04) / step))
        if before is not None and abs(before[0] - bottom) * step < 0.02:
            bottom = before[0]
        index = np.arange(bottom, int(np.ceil((max(contacts) + REACH * thermal) / step)))
        energies = np.asarray(index * step, dtype=np.float64)

        # Reach of the wavevectors: all the cells with electrons, at each energy.
        low = potential[: grid.stop + 1].min() if voltage >= 0 else potential[grid.start :].min()
        here = np.where(energies < min(contacts) + REACH * thermal, potential.min(), low)
        reach = np.maximum(energies - here + 0.1, 0.05)
        reach = reach * (1 + reach / grid.gap[0]) / grid.kinetic[0]

        cells = potential, grid.kinetic, grid.gap, grid.width
        if before is None:
            rate = np.full((len(energies), len(potential)), 1e-3)
            bare = _tunnel.states(energies, reach, *_path(), rate, *cells)
        else:
            lowest, stored = before
            bare = stored[np.clip(index - lowest, 0, len(stored) - 1)]
        for _ in range(4 if before is None else 1):
            rate = self._collide(grid, bare, shift)
            bare = _tunnel.states(energies, reach, *_path(), rate, *cells)

        # The electrons in the valence part of the wave.
        over = np.maximum(energies[:, None] - potential, 0)
        states = bare * (1 + over / (grid.gap + over))
        part = slice(grid.start, grid.stop + 1)
        # Under both contacts there is nothing that crosses, only what stays in the wells.
        sides = potential[: grid.start].min(), potential[grid.stop + 1 :].min()
        used = energies > min(potential[part].min(), max(sides)) - 0.02
        squares, weights = grid.squares(float(energies[-1] - min(potential[0], potential[-1])))
        crossing, filled = _tunnel.exchange(
            energies[used], squares, weights, rate[used], *cells, grid.wells
        )
        filled = filled * (1 + over / (grid.gap + over))[used][:, None, part] / (2 * np.pi)

        levels = _balance(crossing, energies[used], contacts, levels, thermal)
        mu = np.array([contacts[0], *levels, contacts[1]])
        filling = _fermi(energies[used][:, None] - mu, thermal)
        charge = np.empty(len(potential))
        answer = np.empty(len(potential))
        for side, level in ((slice(0, grid.start), 0.0), (slice(grid.stop + 1, None), -voltage)):
            occupied = _fermi(energies - level, thermal)
            charge[side] = occupied @ states[:, side]
            answer[side] = (occupied * (1 - occupied)) @ states[:, side] / thermal
        charge[part] = np.einsum("eb,ebi->i", filling, filled)
        answer[part] = np.einsum("eb,ebi->i", filling * (1 - filling), filled) / thermal
        flow = np.einsum("eb,eb->", crossing[:, 0], filling[:, :1] - filling)
        current = 2 * CHARGE / (2 * np.pi * HBAR) * 1e18 * step * flow
        return DiodeState(
            self,
            voltage,
            potential,
            2 * step * charge * CUBIC,
            float(current),
            _grid=grid,
            _states=(bottom, bare),
            _levels=levels,
            _answer=2 * step * answer,
        )


@dataclass(frozen=True)
class DiodeState:
    """A diode with a voltage.

    Attributes
    ----------
    diode
        The diode.
    voltage
        Voltage of the right contact [V].
    potential
        Bottom of the conduction band at each point ``x`` [eV]. The chemical potential of
        the left contact is zero.
    density
        Electrons at each point [1/cm^3].
    current_density
        Current [A/m^2].
    """

    diode: Diode = field(repr=False)
    voltage: float
    potential: Array = field(repr=False)
    density: Array = field(repr=False)
    current_density: float
    _grid: _Grid = field(repr=False)
    _states: tuple[int, Array] = field(repr=False)
    _levels: Array = field(repr=False)
    _answer: Array = field(repr=False)

    @property
    def x(self) -> Array:
        """Centre of each cell [nm]."""
        return self._grid.x


@dataclass(frozen=True)
class _Grid:
    """Cells of a diode, thin in the barriers and thicker far from them."""

    x: Array
    width: Array
    band: Array
    kinetic: Array
    gap: Array
    permittivity: Array
    coupling: Array
    doping: Array  # [1/nm^3]
    wells: NDArray[np.int64]
    phonon: float

    @classmethod
    def of(cls, diode: Diode, energy: float) -> _Grid:
        """Cut the layers for electrons that reach this kinetic energy [eV]."""
        edges = np.cumsum([0.0, *(layer.thickness for layer in diode.layers)])
        barriers = diode._barriers
        begin, end = edges[barriers[0]], edges[barriers[-1] + 1]
        widths: list[Array] = []
        for layer, start, stop in zip(diode.layers, edges[:-1], edges[1:], strict=True):
            # Short enough for the waves at the chemical potential of this doping.
            wave = (3 * np.pi**2 * layer.doping / CUBIC) ** (1 / 3)
            material = _material(layer)
            fast = np.sqrt(energy * (1 + energy / material.gap) * material.mass / KINETIC)
            largest = min(0.6 / max(wave, 0.3), 1.3 / fast)
            sizes, place = [], float(start)
            while place < stop - 1e-9:
                far = max(begin - place, place - end, 0.0)
                sizes.append(min(largest, diode.cell + 0.1 * far))
                place += sizes[-1]
            widths.append(np.array(sizes) * layer.thickness / sum(sizes))
        owner = np.repeat(np.arange(len(widths)), [len(sizes) for sizes in widths])
        width = np.concatenate(widths)
        materials = [_material(layer) for layer in diode.layers]

        def each(name: str) -> Array:
            return np.array([getattr(material, name) for material in materials])[owner]

        first = np.searchsorted(owner, np.arange(len(widths) + 1))
        wells = [(first[barriers[0]], 0)]
        for before, after in itertools.pairwise(barriers):
            if after > before + 1:
                wells.append((first[before + 1], first[after] - 1))
        wells.append((0, first[barriers[-1] + 1] - 1))
        return cls(
            x=np.cumsum(width) - width / 2,
            width=width,
            band=each("band") - materials[0].band,
            kinetic=KINETIC / each("mass"),
            gap=each("gap"),
            permittivity=each("permittivity"),
            coupling=each("coupling"),
            doping=np.array([layer.doping for layer in diode.layers])[owner] / CUBIC,
            wells=np.array(wells, dtype=np.int64),
            phonon=materials[0].phonon,
        )

    @property
    def start(self) -> int:
        """First cell of the first barrier."""
        return int(self.wells[0, 0])

    @property
    def stop(self) -> int:
        """Last cell of the last barrier."""
        return int(self.wells[-1, 1])

    def squares(self, energy: float) -> tuple[Array, Array]:
        """Squares of the wavevectors along the layers up to an energy, and their weights."""
        nodes, weights = _legendre(24)
        last = energy * (1 + energy / self.gap[0]) / self.kinetic[0]
        return last * nodes**1.5, last * 1.5 * nodes**0.5 * weights / (4 * np.pi)

    def poisson(self, potential: Array, density: Array, answer: Array) -> Array:
        """Potential for a charge that answers to it."""
        between = self.width / self.permittivity
        flux = 2 * VACUUM / (between[1:] + between[:-1])
        filled = np.maximum(density, 1e-12)
        slope = np.maximum(answer, 1e-3 * filled) / filled
        bands = np.zeros((3, len(potential)))
        bands[0, 1:], bands[2, :-1] = flux, flux
        ends = np.append(0, flux) + np.append(flux, 0)
        result = potential - self.band
        bare = result
        for _ in range(100):
            charge = filled * np.exp(np.clip((bare - result) * slope, -3, 3))
            field_ = np.concatenate([[0], flux * np.diff(result), [0]])
            bands[1] = -ends - charge * slope * self.width
            wrong = (self.doping - charge) * self.width - np.diff(field_)
            move = np.clip(solve_banded((1, 1), bands, wrong), -0.1, 0.1)
            result = result + move
            if np.abs(move).max() < 1e-9:
                break
        return np.asarray(result + self.band)

    def neutral(self, temperature: float) -> Array:
        """Potential without a voltage, for a gas that is not quantum."""
        thermal = BOLTZMANN * temperature
        levels = np.linspace(-1.5, 2.5, 1601)
        energies = np.linspace(0, 2.5 + 14 * thermal, 4001)[1:]
        over = energies / self.gap[0]
        waves = np.sqrt(energies * (1 + over) / self.kinetic[0])
        states = waves * (1 + 2 * over) / self.kinetic[0] / (2 * np.pi**2)
        filling = _fermi(energies[:, None] - levels, thermal)
        density = (energies[1] - energies[0]) * states @ filling
        potential = self.band - np.interp(np.maximum(self.doping, 1e-8), density, levels)
        potential = np.where(self.band > 0.05, self.band, potential)
        for _ in range(200):
            filled = np.interp(-potential, levels, density)
            answer = np.interp(-potential, levels, np.gradient(density, levels))
            result = self.poisson(potential, filled, answer)
            move = np.clip(result - potential, -0.1, 0.1)
            potential = potential + move
            if np.abs(move).max() < 1e-4:
                break
        return np.asarray(potential)


def _passes_the_peak(before: Sequence[DiodeState], state: DiodeState) -> bool:
    """Whether the current stops growing here while the voltage grows."""
    sizes = [abs(each.current_density) for each in (*before, state)]
    grows = abs(state.voltage) > abs(before[-1].voltage)
    return grows and sizes[-1] < sizes[-2] == max(sizes)


def _material(layer: Layer) -> Material:
    """Material of a layer, which is never a name after it is made."""
    assert isinstance(layer.material, Material)
    return layer.material


def _fermi(energies: Array, thermal: float) -> Array:
    return np.asarray(1 / (1 + np.exp(np.clip(energies / thermal, -700, 700))))


def _legendre(count: int) -> tuple[Array, Array]:
    """Nodes and weights of Gauss from 0 to 1."""
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return (nodes + 1) / 2, weights / 2


def _path(count: int = 16) -> tuple[NDArray[Any], NDArray[Any]]:
    """Nodes and weights from 0 to 1, on half an ellipse below the real axis."""
    nodes, weights = _legendre(count)
    angle = np.pi * nodes
    return (
        (1 - np.cos(angle)) / 2 - 0.35j * np.sin(angle),
        np.pi * weights * (np.sin(angle) / 2 - 0.35j * np.cos(angle)),
    )


def _balance(
    crossing: Array, energies: Array, contacts: tuple[float, float], levels: Array, thermal: float
) -> Array:
    """Chemical potential of each well, where as many electrons arrive as leave."""
    wells = slice(1, -1)
    total = crossing.sum(axis=2)
    for _ in range(100):
        mu = np.array([contacts[0], *levels, contacts[1]])
        filling = _fermi(energies[:, None] - mu, thermal)
        slopes = filling * (1 - filling) / thermal
        arrive = np.einsum("ebc,ec->b", crossing, filling)
        wrong = (arrive - np.einsum("eb,eb->b", total, filling))[wells]
        jacobian = np.einsum("ebc,ec->bc", crossing, slopes)
        jacobian -= np.diag(np.einsum("eb,eb->b", total, slopes))
        jacobian = jacobian[wells, wells]
        scale = np.abs(np.diag(jacobian)) + 1e-300
        # The small part is for a well so empty or so full that its level does not matter.
        scaled = jacobian / scale[:, None] - 1e-12 * np.eye(len(scale))
        move = np.linalg.solve(scaled, -wrong / scale)
        move = np.clip(move, -5 * thermal, 5 * thermal)
        levels = np.clip(levels + move, min(contacts) - 0.5, max(contacts) + 0.5)
        if np.abs(move).max(initial=0) < 1e-6 * thermal:
            break
    return levels
