# quansport

[![CI](https://github.com/Alisama20/quansport/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/quansport/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/quansport)](https://pypi.org/project/quansport/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A small Python library for quantum transport: how electrons cross very small structures, such as a tunnel diode, a molecule, a strip of a semiconductor or a ribbon of graphene.

- **Tunnel diodes** from their layers to their current, with the collisions of the electrons. Nothing is fitted.
- **Transmission** of each channel, with the shot noise.
- **Currents** at any voltage and temperature, conductance and thermopower.
- **Charge** and density of states in each site, for the electrons of each contact.
- **Bound states and resonances**, with their width. The integrals do not miss them, even if they are very narrow.
- **Magnetic fields**, and potentials of any shape.
- **Layers with doping**, where the potential follows the charge (Schrödinger and Poisson).

It only needs NumPy, SciPy and Numba.

<img width="860" alt="Electrons leave a narrow gap on the left and gather in branches as they cross a semiconductor with weak disorder" src="docs/images/branched_flow.png">

## Installation

```bash
pip install quansport
```

## Quick start

Two barriers of 0.3 eV in gallium arsenide, with a well between them:

```python
import numpy as np
from quansport import chain

step = 0.1  # nm
x = np.arange(0, 20, step)
barriers = (abs(x - 6) < 1.5) | (abs(x - 14) < 1.5)
device = chain(np.where(barriers, 0.3, 0), step, mass=0.067)

device.transmission([0.05, 0.0862, 0.12])  # 0.001, 0.998 and 0.018, at these energies [eV]

levels = device.levels(0.05, 0.15)
levels.energy  # 0.0862 eV
levels.width  # 0.0044 eV

device.current(left=0.09, right=0.08, temperature=4)  # 4.15e-07 A
device.charge(left=0.09, right=0.08, temperature=4)  # electrons in each of the 200 points
```

Energies are in eV, lengths in nm, temperatures in K and currents in A. The current has both spins. `current_density` gives A/m² for layers that are wide in the other two directions.

A diode for terahertz oscillators, from its layers:

```python
from quansport import Diode, Layer

contact = [Layer(20, "InGaAs", 3e18), Layer(100, "InGaAs", 3e17), Layer(10, "InGaAs")]
barrier, well = Layer(1.465, "AlAs"), Layer(5.567, "InGaAs")  # 5 and 19 atomic layers

diode = Diode([*contact, barrier, well, barrier, *contact[::-1]])
curve = diode.sweep(np.arange(0, 1.4, 0.05))
curve.peak  # 7.1e+08 A/m2 at 0.65 V, which is 71 kA/cm2
curve.valley  # 1.1e+08 A/m2, 11 kA/cm2
```

Thickness in nm and doping in 1/cm³. This diode exists, and its peak is at 60 kA/cm² and 0.69 V [3].

A molecule with one level, whose energy goes up as it fills:

```python
from quansport import molecule

level = molecule(0.3, left=0.1, right=0.1)  # energy and rate of escape to each metal [eV]
level.current(0.5, -0.5, temperature=298)  # 1.96e-05 A
level.charged(1.5, 0.5, -0.5, temperature=298).current(0.5, -0.5, temperature=298)  # 7.81e-06 A
```

A strip in a magnetic field. The electrons go along the edges, and the conductance is a whole number:

```python
from quansport import strip


def impurity(x, y):
    return 0.05 * np.exp(-((x - 100) ** 2 + (y - 70) ** 2) / 200)


hall = strip(length=200, width=150, step=5, mass=0.067, potential=impurity, field=6)
hall.transmission(0.012)  # 1.000
hall.local_density(0.012, side="left")  # at the points hall.sites
```

Layers with doping. The charge changes the potential, and the program finds both:

```python
from quansport import Layers

doping = np.full(120, 1e18)  # donors in each cubic centimetre
doping[40:80] = 1e16
state = Layers(np.zeros(120), step=0.5, mass=0.067, doping=doping).solve(voltage=0.05)

state.current_density  # 7.82e+09 A/m2
state.density[60]  # 2.8e+17 electrons in each cubic centimetre
state.potential  # at the 120 points [eV]
```

## Devices

| Function | Device |
|---|---|
| `chain(potential, step, mass)` | a line, or flat layers; the mass can change |
| `molecule(hamiltonian, left, right)` | levels or orbitals between two metals |
| `strip(length, width, step, mass, potential, field)` | two-dimensional gas between two walls |
| `graphene(length, width, edge, potential, field)` | ribbon with zigzag or armchair edges |
| `lattice(cell, period, slices, bond, hopping, ...)` | any lattice with neighbours at the same distance |
| `Device(blocks, hoppings, left, right)` | your own Hamiltonian |
| `Layers(band, step, mass, doping, permittivity)` | semiconductors with doping, where the potential follows the charge |
| `Diode(layers, temperature)` | one barrier or more, with collisions |
| `BallisticTransistor(mass, oxide, ...)` | transistor without collisions |

A potential is a function of `x` and `y`. Where it is infinite there are no sites, so it can also cut the shape of the device. A contact is any object with a method `self_energy(energies)`.

## Examples

The picture above is [`branched_flow.py`](examples/branched_flow.py), with 70 000 points.

[`hall.py`](examples/hall.py): conductance of a strip with impurities, and the electrons that enter on the left.

<img width="820" alt="Conductance against the magnetic field, with steps at two and one quanta, and maps of the electrons without a field and at 5.5 tesla, where they go along one edge" src="docs/images/hall.png">

[`benzene.py`](examples/benzene.py): the electrons go around the ring on both sides, and the waves cancel if the contacts are not opposite.

<img width="780" alt="Transmission of a ring of six atoms with the right contact at two different atoms" src="docs/images/benzene.png">

[`oscillator.py`](examples/oscillator.py): barriers of a terahertz oscillator. With one atomic layer less, the current is more than twice as high. The most that the diode can give goes from 0.06 to 0.16 and 0.33 mW for each square micrometre.

<img width="820" alt="Current against voltage of diodes with barriers of four, five and six atomic layers, and the band and the electrons of one of them at the peak" src="docs/images/oscillator.png">

[`diode.py`](examples/diode.py): resonant tunnelling diode, where the current goes down when the voltage goes up.

<img width="780" alt="Bands of two barriers with a level in the well, and current against voltage at 77 and 300 kelvin" src="docs/images/diode.png">

[`diode_charge.py`](examples/diode_charge.py): another diode, where the potential follows the charge. The electrons in the well raise its level, so there are two currents for the same voltage. Real diodes do this too [2].

<img width="780" alt="Current against voltage, with a jump at 0.5 volts if the voltage goes up and at 0.3 volts if it goes down, and the two potentials at 0.4 volts" src="docs/images/diode_charge.png">

[`graphene.py`](examples/graphene.py): the conductivity of graphene without electrons. [`transistor.py`](examples/transistor.py): transistor without collisions, and a level that fills.

## Against measured diodes

[`benchmarks/diodes.py`](benchmarks/diodes.py) calculates ten diodes that other people made and measured. It only takes their layers and the mobility of the pure materials.

<img width="900" alt="Current against voltage of three diodes with their measured peaks and valleys, voltage of the peak of seven diodes, and current of the peak against the temperature, measured and calculated" src="docs/images/measured_diodes.png">

| | Calculated | Measured |
|---|---|---|
| InGaAs, diode 1: peak [3] | 71 kA/cm² at 0.67 V | 60 kA/cm² at 0.69 V |
| its valley | 11 kA/cm² | 11 kA/cm² |
| InGaAs, diode 2: peak [3] | 78 kA/cm² at 0.92 V | 108 kA/cm² at 0.86 V |
| its valley | 12 kA/cm² | 22 kA/cm² |
| InGaAs, diode 3: peak [3] | 175 kA/cm² at 1.40 V | 195 kA/cm² at 1.36 V |
| its valley | 27 kA/cm² | 57 kA/cm² |
| GaAs with two wells: voltage of the peak in seven diodes [4] | 17 to 123 mV, in the same order | 10 to 154 mV |
| how the peak grows with the temperature, as an energy [4] | 4.5 meV of error on average | the theory of [4] has 7.9 meV |

Each voltage takes one or two seconds. The commercial program of [3] takes 87. Its peaks for the same three diodes are 63, 110 and some 270 kA/cm².

**What does not agree:** in five of the seven diodes of GaAs the current is 2.5 to 2.9 times the measured one, and I do not know why. One more atomic layer in each barrier would only take a third of it. In two of the diodes of InGaAs the valley is half of the real one.

## Accuracy

| Quantity | Reference | Difference |
|---|---|---|
| Transmission of one level | formula of Breit and Wigner | 1e-15 |
| Barrier of 1 nm and 0.3 eV | formula | 2e-4 with a step of 0.025 nm, second order |
| Channels of a strip or a ribbon | whole numbers | 1e-6 |
| Heat over charge in an open wire | Wiedemann and Franz | 1e-13 |
| Current through a level of 1e-10 eV | formula | 1e-8 |
| Conductivity of graphene without electrons | $`4e^2/\pi h`$, for a very wide sheet [1] | 1% |
| Fano factor of graphene without electrons | 1/3, for a very wide sheet [1] | 3% |
| Potential of a uniform layer with doping | integral of Fermi | 1e-5 eV with a step of 0.25 nm, second order |
| Potential between two dopings | difference of the chemical potentials | 4e-4 eV of 0.11 eV |
| Potential of heavy electrons | classical gas, with another program | 2e-4 eV |

The transmission of a line of 1000 points at 1000 energies takes 0.04 s, and a strip of 100 × 99 points takes 0.35 s for each energy. The diode with charge takes about half a second for each voltage.

How it works is in [`docs/method.md`](docs/method.md).

## Limits

- Only `Diode` has collisions. In the others the electrons do not lose energy or phase inside the device.
- `Diode` has no collisions with the steps of the layers, with the donors or between electrons. Its valleys can be half of the real ones.
- The electrons only see each other through the mean potential of `charged` and `Layers`. There are no steps of the Coulomb blockade.
- In `Layers` the band is parabolic and all the donors are ionized. The electrons move along the layers with the mass of the first point.
- The `reservoirs` of `Layers` fill the well before a barrier, but the current of the electrons caught there is not included. `Diode` includes it.
- There are two contacts, at the ends.
- Very narrow resonances can be missed in the integrals if a slice has more than eight sites.

For large systems with any shape and many contacts, see [Kwant](https://kwant-project.org/).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The original coursework is in the tag [`coursework`](https://github.com/Alisama20/quansport/tree/coursework).

## References

1. J. Tworzydło, B. Trauzettel, M. Titov, A. Rycerz and C. W. J. Beenakker, *Physical Review Letters* **96**, 246802 (2006).
2. V. J. Goldman, D. C. Tsui and J. E. Cunningham, *Physical Review Letters* **58**, 1256 (1987).
3. D. Cimbri, B. Yavas-Aydin, F. Hartmann, F. Jabeen, L. Worschech, S. Höfling and E. Wasige, *IEEE Transactions on Electron Devices* **69**, 4638 (2022), and the [thesis](https://theses.gla.ac.uk/83642/) of D. Cimbri, University of Glasgow (2023).
4. C. P. Allford, R. E. Legg, R. A. O'Donnell, P. Dawson, M. Missous and P. D. Buckle, *Semiconductor Science and Technology* **30**, 105035 (2015). Data: [doi.org/10.17035/d.2015.100109](https://doi.org/10.17035/d.2015.100109), CC BY 4.0.
5. I. Vurgaftman, J. R. Meyer and L. R. Ram-Mohan, *Journal of Applied Physics* **89**, 5815 (2001).

The coursework followed *Nanoelectronics* by M. Baldo and *Quantum Transport: Atom to Transistor* by S. Datta.

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Nanoelectronics* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE)
