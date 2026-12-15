# %% tags=["remove-cell"]
# Copyright 2026 Quantum Motion Technologies Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# %% [markdown]
# # 4. Resource estimation
#
# In this tutorial, we estimate the fault-tolerant resources of quantum phase estimation
# (QPE) with the Qualtran backend, and compare three Hamiltonian simulation methods:
# Trotterisation, QDRIFT and qubitisation.
#
# A fair comparison needs every method to reach the same accuracy. The `from_error`
# constructors are the natural starting point: they size an algorithm from an error
# bound, need nothing but the Hamiltonian, and work at any system size. Because the
# bounds are conservative, they usually overestimate the parameters, and by different
# amounts for each method, so equal bounds don't mean equal accuracy.
# For this comparison, we refine the parameters by calibrating them against the
# *measured* energy error of each method on small systems, and compare the cost of
# reaching the same measured accuracy.

# %% [markdown]
# ## 4.1. Hamiltonian simulation methods
#
# We write the qubit Hamiltonian as a linear combination of Pauli strings, $H = c_0 I +
# \sum_{j=1}^{L} h_j P_j$, with 1-norm $\lambda = |c_0| + \sum_j |h_j|$. QPE needs
# controlled applications of the time-evolution operator $e^{-iHt}$ (or a unitary with
# the same eigenvectors), and the three methods below build it in different ways. We
# use the evolution time $t = \pi/\lambda$ from `max_unaliased_time`, so that the
# eigenphases $E_k t$ stay within $[-\pi, \pi]$.
#
# - **Trotterisation** (`Trotter`) [[Lloyd
# (1996)](https://doi.org/10.1126/science.273.5278.1073), [Suzuki
# (1991)](https://doi.org/10.1063/1.529425)]: Approximates $e^{-iHt}$ with a product of
# exponentials of the individual Pauli terms, repeated over `num_steps` time steps $r$.
# We use the second-order (symmetric) product formula, where each step costs $2L$ Pauli
# rotations. Its error falls as $r^{-2}$.
#
# - **QDRIFT** (`QDRIFT`) [[Campbell
# (2019)](https://doi.org/10.1103/PhysRevLett.123.070503)]: A randomised product formula
# that builds the evolution from `num_samples` Pauli rotations $N$, sampling each term
# $P_j$ with probability $|h_j|/\lambda$. The cost doesn't depend on $L$, but many
# samples are needed for high precision.
#
# - **Qubitisation** (`Qubitisation`) [[Low and Chuang
# (2019)](https://doi.org/10.22331/q-2019-07-12-163), [Babbush et al.
# (2018)](https://doi.org/10.1103/PhysRevX.8.041015)]: Encodes $H/\lambda$ in a block of
# a larger unitary (a linear combination of unitaries (LCU) block encoding, built from
# PREPARE and SELECT oracles), then builds a quantum walk operator whose eigenphases are
# $\pm\arccos(E_k/\lambda)$. There is no error from splitting the exponential. The only
# approximation is in PREPARE: the Qualtran backend implements it with
# `QROMRotationTree`, a tree of rotations whose angles are stored with `angle_bits` bits
# of precision. The cost is mostly Toffoli gates rather than arbitrary rotations, but it
# needs extra ancilla qubits, which grow with $\log L$ and with `angle_bits`, and each
# walk step costs $\mathcal{O}(L)$.

# %% [markdown]
# ## 4.2. Setup
#
# We fix the QPE algorithm to textbook phase estimation (`TextbookQPE`) and the
# fermion-to-qubit mapping to Jordan-Wigner. As test systems, we use random Hamiltonians
# from `random_hamiltonian.py` with 2 to 5 spatial orbitals (4 to 10 qubits) and 2
# electrons. These Hamiltonians are not real molecules: their one- and two-body
# integrals are dense, so the number of Pauli terms grows quickly with the system size.
#
# We use `IdentityStateprep`, which prepares $|0\ldots0\rangle$ without any gates, as a
# placeholder for the initial state. Preparing a state with a good overlap with the
# ground state is a separate problem, and doesn't change the cost of the simulation and
# phase estimation that we compare here. The simulation errors below are measured on
# the ground state energy, assuming such a state.
#
# The goal of this study is to answer which simulation method is cheapest, and what it
# costs in qubits, for a given system size and target accuracy.

# %%
from math import ceil, log2
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from qualtran.resource_counting import GateCounts
from qualtran.surface_code import get_ccz2t_costs_from_grid_search
from random_hamiltonian import generate_random_sq_hamiltonian

from quiche import QPESpec
from quiche.algorithms import (
    QDRIFT,
    IdentityStateprep,
    QROMRotationTree,
    Qubitisation,
    SimulationAlgorithm,
    TextbookQPE,
    Trotter,
)
from quiche.algorithms.simulation import max_unaliased_time
from quiche.chemistry import Mapping
from quiche.core import PauliSum
from quiche.resources.logical import (
    logical_gate_resources,
    logical_qubit_resources,
    logical_rotations_to_tgates,
)

MAPPING = Mapping.JordanWigner
SEED = 1
NUM_ELECTRONS = 2
TROTTER_ORDER = 2
CHEMICAL_ACCURACY = 1.6e-3  # Hartree

# Half of chemical accuracy for the simulation error, half for the QPE readout.
SIMULATION_ERROR = CHEMICAL_ACCURACY / 2
READOUT_ERROR = CHEMICAL_ACCURACY / 2
ROTATION_SYNTHESIS_ERROR = 1e-3  # total error of synthesising all rotations

# Physical assumptions for the surface code cost model.
PHYS_ERR = 1e-3  # physical error rate per operation
CYCLE_TIME_US = 1.0  # surface code cycle time in microseconds
PHYS_ERROR_BUDGET = 1e-2  # allowed failure probability of the whole computation

METHODS = (Trotter, QDRIFT, Qubitisation)
STYLE = {
    Trotter: {"color": "tab:blue", "marker": "o"},
    QDRIFT: {"color": "tab:orange", "marker": "s"},
    Qubitisation: {"color": "tab:green", "marker": "^"},
}


def load_system(n_orb: int) -> PauliSum:
    """Random qubit Hamiltonian with n_orb spatial orbitals."""
    rng = np.random.default_rng([SEED, n_orb])
    sq_ham = generate_random_sq_hamiltonian(n_orb=n_orb, n_elec=NUM_ELECTRONS, rng=rng)
    return sq_ham.to_qubit_hamiltonian(mapping=MAPPING)


def build_simulation(
    method: type[SimulationAlgorithm], ham: PauliSum, param: int
) -> SimulationAlgorithm:
    """Build a simulation algorithm with its precision parameter set explicitly."""
    time = max_unaliased_time(ham)
    if method is Trotter:
        return Trotter(ham, time, order=TROTTER_ORDER, num_steps=param)
    if method is QDRIFT:
        return QDRIFT(ham, time, num_samples=param, seed=SEED)
    return Qubitisation(ham, QROMRotationTree(angle_bits=param))


# %% [markdown]
# ## 4.3. Calibrated parameters
#
# Each method has one precision parameter: `num_steps` for Trotterisation, `num_samples`
# for QDRIFT and `angle_bits` for qubitisation. To find the parameter that reaches a
# given accuracy, we calibrated each method on the random Hamiltonians above, by
# computing exactly the energy that QPE would read out:
#
# - **Trotterisation**: QPE applies powers of the product formula $S_2(t/r)^r$, which
# has the same eigenvectors as a single step. We diagonalise the dense matrix of one
# step and take the eigenphase of the eigenvector with the largest overlap with the
# exact ground state.
# - **QDRIFT**: The Qualtran backend draws one sequence of $N$ rotations from `seed`,
# and every power of $U$ in QPE repeats that same sequence. We diagonalise the dense
# matrix of the sampled unitary in the same way, and average the error over several
# seeds.
# - **Qubitisation**: The walk operator encodes exactly the Hamiltonian $\tilde{H}$
# whose term weights are the probabilities prepared by the rounded rotation angles. We
# rebuild these probabilities from the angles that Qualtran's `RotationTree` stores in
# QROM, and diagonalise $\tilde{H}$.
#
# In each case, the error is the distance from the exact ground state energy in the
# 2-electron sector. The calibration needs dense $2^n \times 2^n$ matrices, so it is
# limited to small systems and isn't run in this tutorial; we only load its results.
# For each target error, we take the smallest calibrated parameter from which every
# larger parameter in the sweep also meets the target, because the qubitisation error
# doesn't fall monotonically with `angle_bits`.
#
# Here are the measured errors for 3 spatial orbitals (6 qubits, 117 Pauli terms), on a
# coarse grid of each parameter.

# %%
# Measured simulation errors (Ha) for 3 spatial orbitals; QDRIFT errors are averaged
# over seeds 1 to 5.
# fmt: off
MEASURED_ERRORS_3_ORB = {
    Trotter: {
        "num_steps": [1, 5, 10, 15, 20, 25, 30, 35],
        "error": [
            1.92e-03, 7.62e-05, 1.90e-05, 8.46e-06, 4.76e-06, 3.05e-06, 2.12e-06,
            1.55e-06,
        ],
    },
    QDRIFT: {
        "num_samples": [
            100, 250, 1000, 2500, 10_000, 25_000, 100_000, 250_000, 1_000_000,
            2_500_000,
        ],
        "error": [
            7.14e-01, 5.57e-01, 2.36e-01, 8.83e-02, 2.39e-02, 1.76e-02, 1.56e-02,
            3.16e-03, 1.89e-03, 2.93e-03,
        ],
    },
    Qubitisation: {
        "angle_bits": list(range(2, 21, 2)),
        "error": [
            5.32e-01, 6.98e-01, 1.14e-01, 9.89e-04, 1.04e-02, 8.71e-04, 8.36e-04,
            1.71e-04, 1.05e-06, 1.13e-05,
        ],
    },
}
# fmt: on

# Calibrated parameter for a simulation error of 8e-4 Ha for each number of spatial
# orbitals, and whether it was extrapolated beyond the measured range.
CALIBRATED_PARAMS = {
    2: {Trotter: (3, False), QDRIFT: (3_700_000, True), Qubitisation: (13, False)},
    3: {Trotter: (2, False), QDRIFT: (16_000_000, True), Qubitisation: (15, False)},
    4: {Trotter: (4, False), QDRIFT: (130_000_000, True), Qubitisation: (13, False)},
    5: {Trotter: (1, False), QDRIFT: (640_000_000, True), Qubitisation: (16, False)},
}

# %% [markdown]
# ## 4.4. Metrics
#
# For each calculation, we build the full QPE circuit as a Qualtran bloq with
# `QPESpec.to_qualtran()` and compute the following metrics.
#
# **Logical metrics** (fault-tolerant gate counts, independent of the hardware):
#
# - **Logical qubits**: The maximum number of logical qubits in use at any point of the
# circuit.
# - **Toffoli count**: The number of gates that cost one Toffoli each (Toffoli and AND
# gates). Qubitisation is built mostly from these.
# - **T count**: The total cost in T gates. Each gate in the Toffoli count is converted
# into 4 T gates. Trotterisation and QDRIFT are built almost entirely from
# arbitrary-angle $R_z$ rotations, which are converted into T gates by synthesis. We use
# `logical_rotations_to_tgates`, which spends about
# $3\log_2(N_{\mathrm{rot}}/\epsilon_{\mathrm{rot}})$ T gates per rotation, where
# $N_{\mathrm{rot}}$ is the number of rotations and $\epsilon_{\mathrm{rot}} = 10^{-3}$
# is the total synthesis error, shared equally between the rotations [[Ross and
# Selinger (2016)](https://arxiv.org/abs/1403.2975)].
#
# **Physical metrics** (for the surface code):
#
# - **Physical qubits**: The number of physical qubits for the data block and the magic
# state factories.
# - **Runtime**: The wall-clock time to run the algorithm once.
# - **Spacetime volume**: Physical qubits $\times$ runtime, in qubit-hours.
#
# For the physical metrics, we use the CCZ $\to$ 2T factory model of [Gidney and Fowler
# (2019)](https://doi.org/10.22331/q-2019-04-30-135) as implemented in
# `qualtran.surface_code`. `get_ccz2t_costs_from_grid_search` searches over magic state
# factories and code distances and returns the layout with the smallest spacetime
# volume. It fails when no factory in its search space is good enough for the requested
# number of T gates, so we record those cases as missing data. We assume a physical
# error rate of $10^{-3}$ and a surface code cycle time of $1\,\mu\mathrm{s}$
# [[Fowler et al. (2012)](https://doi.org/10.1103/PhysRevA.86.032324), [Gidney and Ekerå
# (2021)](https://doi.org/10.22331/q-2021-04-15-433)], and allow the whole computation
# to fail with probability $10^{-2}$.
#
# The number of QPE bits $m$ sets the readout resolution. Textbook QPE rounds the phase
# to a multiple of $2^{-m}$, which is an energy resolution of
# $2^{-m}\max_\phi|dE/d\phi|$. We choose the smallest $m$ that gives a resolution of
# $8\times10^{-4}$ Ha for every method, using `energy_phase_derivative`. Qubitisation
# needs about $\log_2\pi \approx 1.7$ more bits than the product formulas, because its
# energy $E = \lambda\cos(2\pi\phi)$ changes faster with the phase.


# %%
def get_physical_resources(gates: GateCounts, n_qubits: int) -> dict[str, float]:
    """Physical surface code costs, or NaNs if no valid layout exists."""
    try:
        cost, _, _ = get_ccz2t_costs_from_grid_search(
            n_logical_gates=gates,
            n_algo_qubits=n_qubits,
            phys_err=PHYS_ERR,
            error_budget=PHYS_ERROR_BUDGET,
            cycle_time_us=CYCLE_TIME_US,
        )
    except ValueError:
        # No magic state factory is reliable enough for this many T gates.
        return {
            "physical_qubits": np.nan,
            "runtime_hr": np.nan,
            "spacetime_qubit_hr": np.nan,
        }

    return {
        "physical_qubits": cost.footprint,
        "runtime_hr": cost.duration_hr,
        "spacetime_qubit_hr": cost.qubit_hours,
    }


def estimate_resources(simulation: SimulationAlgorithm) -> dict[str, Any]:
    """Logical and physical resource estimates for a single QPE calculation."""
    num_bits = ceil(log2(simulation.energy_phase_derivative / READOUT_ERROR))
    stateprep = IdentityStateprep(size=simulation.hamiltonian.num_qubits)
    bloq = QPESpec(stateprep, simulation, TextbookQPE(num_bits=num_bits)).to_qualtran()

    gates = logical_gate_resources(bloq)
    gates_t = logical_rotations_to_tgates(
        gates, ROTATION_SYNTHESIS_ERROR, rotation_synthesis="direct"
    )
    n_qubits = logical_qubit_resources(bloq)

    return {
        "method": type(simulation).__name__,
        "qpe_bits": num_bits,
        "logical_qubits": n_qubits,
        "rotations": gates.rotation,
        "toffoli": gates_t.toffoli + gates_t.and_bloq,
        "t_count": gates_t.total_t_count(),
        **get_physical_resources(gates_t, n_qubits),
    }


# %% [markdown]
# ## 4.5. Cost vs. measured accuracy
#
# First, we fix the system at 3 spatial orbitals and estimate the resources at every
# measured parameter value. Plotting the cost against the measured simulation error
# shows how much each method pays for accuracy, without going through any error bound.

# %%
PARAM_NAMES = {Trotter: "num_steps", QDRIFT: "num_samples", Qubitisation: "angle_bits"}

ham3 = load_system(3)
rows = []
for method in METHODS:
    data = MEASURED_ERRORS_3_ORB[method]
    for param, error in zip(data[PARAM_NAMES[method]], data["error"], strict=True):
        sim = build_simulation(method, ham3, param)
        rows.append({"param": param, "error": error, **estimate_resources(sim)})

df_acc = pd.DataFrame(rows)
df_acc.set_index(["method", "param"])


# %%
metrics = [
    ("t_count", "T count"),
    ("logical_qubits", "Logical qubits"),
    ("spacetime_qubit_hr", "Spacetime volume (qubit-hours)"),
]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (metric, label) in zip(axes, metrics, strict=True):
    for method in METHODS:
        group = df_acc[df_acc["method"] == method.__name__]
        ax.plot(
            group["error"],
            group[metric],
            linestyle="",
            label=method.__name__,
            **STYLE[method],
        )
    ax.axvline(SIMULATION_ERROR, color="grey", linestyle=":", label="Target")
    ax.set_xscale("log")
    ax.set_yscale("log" if metric != "logical_qubits" else "linear")
    ax.set_xlim(2, 5e-7)  # higher accuracy to the right
    ax.set_xlabel("Measured simulation error (Ha)")
    ax.set_ylabel(label)
    ax.grid(visible=True, which="major", alpha=0.3)
axes[0].legend()
fig.suptitle("Resources vs. measured accuracy (3 spatial orbitals)", y=1.02)
fig.tight_layout()
plt.show()

# %% [markdown]
# Each point is one measured parameter value. A few things to notice:
#
# - **Trotterisation** error falls as $r^{-2}$ and its T count grows slightly faster
# than $r$, so the cost grows roughly as $\epsilon^{-1/2}$.
# - **QDRIFT** error falls roughly as $N^{-1/2}$. The Qualtran backend reuses one random
# sequence of rotations for every power of $U$, so QPE reads out the eigenphase of that
# single sampled unitary, whose deviation from $e^{-iHt}$ is a random walk over $N$
# rotations. The error also varies between seeds, which is why its points scatter.
# QDRIFT is the most expensive method at every accuracy here, and would need of the
# order of $10^{7}$ samples to reach the target.
# - **Qubitisation** is about $25\times$ cheaper in T gates than Trotterisation at the
# target, and its cost grows slowly with accuracy. Each extra angle bit adds about 2
# logical qubits, so the price of accuracy is paid in qubits instead of gates. Its
# error doesn't fall monotonically with `angle_bits`, because the rounding errors of the
# individual angles can cancel or add up.
# - Qubitisation needs more logical qubits than the product formulas at every accuracy,
# and the gap grows with `angle_bits` (42 to 78 here, vs. 23). Trotterisation and
# QDRIFT both need 23 logical qubits at every accuracy, so their points lie on top of
# each other in the middle plot.

# %% [markdown]
# ## 4.6. Cost vs. system size
#
# Next, we fix the simulation error at $8\times10^{-4}$ Ha, so that together with the
# readout resolution the energy is within chemical accuracy, and increase the system
# size from 2 to 5 spatial orbitals. We use the calibrated parameters for each size.
#
# QDRIFT needs too many samples at this accuracy to calibrate with dense matrices. Its
# measured error falls roughly as $N^{-1/2}$, but with a lot of noise, so we extrapolate
# with this power law to estimate the number of samples. These values are only
# order-of-magnitude estimates, and we mark them with open markers.

# %%
rows = []
for n_orb, params in CALIBRATED_PARAMS.items():
    ham = load_system(n_orb)
    for method in METHODS:
        param, extrapolated = params[method]
        sim = build_simulation(method, ham, param)
        rows.append(
            {
                "n_orb": n_orb,
                "num_terms": ham.num_words,
                "param": param,
                "extrapolated": extrapolated,
                **estimate_resources(sim),
            }
        )

df_size = pd.DataFrame(rows)
df_size.set_index(["n_orb", "method"])


# %%
def plot_metrics(df: pd.DataFrame, x: str, xlabel: str) -> tuple[Figure, np.ndarray]:
    """Plot the logical (top row) and physical (bottom row) metrics against x."""
    metrics = [
        ("logical_qubits", "Logical qubits"),
        ("toffoli", "Toffoli count"),
        ("t_count", "T count"),
        ("physical_qubits", "Physical qubits"),
        ("runtime_hr", "Runtime (hours)"),
        ("spacetime_qubit_hr", "Spacetime volume (qubit-hours)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for ax, (metric, label) in zip(axes.flat, metrics, strict=True):
        for method in METHODS:
            group = df[df["method"] == method.__name__]
            ax.plot(group[x], group[metric], label=method.__name__, **STYLE[method])
            extrapolated = group[group["extrapolated"]]
            ax.plot(
                extrapolated[x],
                extrapolated[metric],
                linestyle="",
                markerfacecolor="white",
                **STYLE[method],
            )
        ax.set_ylabel(label)
        ax.set_yscale("log" if metric != "logical_qubits" else "linear")
        ax.set_xticks(sorted(df[x].unique()))
        ax.grid(visible=True, which="major", alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel(xlabel)
    axes[0, 0].legend()
    fig.tight_layout()
    return fig, axes


fig, axes = plot_metrics(df_size, x="n_orb", xlabel="Number of spatial orbitals")
fig.suptitle(
    r"Resources vs. system size ($8\times10^{-4}$ Ha simulation error)", y=1.02
)
plt.show()

# %% [markdown]
# The trends follow the cost of each method:
#
# - **Qubitisation** has the lowest T count, runtime and spacetime volume at every
# size, with $3.7\times10^{7}$ to $1.4\times10^{10}$ T gates and a runtime from about
# 0.4 to 180 hours. Its T count grows with the number of terms $L$, which goes from 26
# to 875.
# - **Trotterisation** costs between $1.0\times10^{9}$ and $1.1\times10^{11}$ T gates.
# Qubitisation's advantage shrinks from about $27\times$ fewer T gates at 2 orbitals to
# $8\times$ at 5 orbitals. The calibrated number of steps doesn't grow with the system
# size (it even drops to a single step at 5 orbitals): the 1-norm $\lambda$ of these
# random Hamiltonians grows quickly, so $t = \pi/\lambda$ and the Trotter error of each
# step shrink. Its runtime grows from about 30 to 3,900 hours.
# - **QDRIFT** needs $3.5\times10^{13}$ to $5.9\times10^{16}$ T gates, and no magic
# state factory in the search space can produce that many within the error budget, so
# its physical metrics are missing. Its extrapolated number of samples grows quickly
# with $\lambda$, from $3.7\times10^{6}$ to $6.4\times10^{8}$.
# - Qubitisation needs about 3 times as many logical qubits (57 to 83, vs. 20 to 29),
# but only 17 to 34% more physical qubits, because the magic state factories dominate
# the physical footprint.
# - Trotterisation and QDRIFT have the same logical qubit and Toffoli counts, so their
# lines overlap. Their Toffoli gates come from the inverse quantum Fourier transform,
# which all three methods share.

# %% [markdown]
# ## 4.7. Takeaways
#
# - **Use `from_error` as a starting point, and compare methods at equal measured
# accuracy where possible.** The bounds behind `from_error` are conservative by
# different amounts, so equal bounds don't mean equal accuracy.
# - **Qubitisation** has the lowest T count, runtime and spacetime volume in this
# study, with about $8$ to $27\times$ fewer T gates than Trotterisation. Its price is
# about $3\times$ as many logical qubits, but only a modest increase in physical qubits.
# - **Trotterisation**: A second-order product formula with a handful of steps is
# enough for chemical accuracy on these systems.
# - **QDRIFT**, as implemented in the Qualtran backend, is the most expensive method,
# because QPE reads out the eigenphase of a single sampled unitary, whose error only
# falls roughly as $N^{-1/2}$.
#
# These results come with some caveats:
#
# - The calibration uses dense matrices, so it is limited to small systems (up to 10
# qubits here). The QDRIFT parameters are extrapolated beyond the measured sample
# counts, and the trends for larger systems are an extrapolation too.
# - The Trotter and QDRIFT errors depend on the Hamiltonian. The calibrated parameters
# are only valid for these random Hamiltonians, with $t = \pi/\lambda$.
# - The product formula T counts are dominated by rotation synthesis. A cheaper
# synthesis method would narrow the gap to qubitisation.
# - The random Hamiltonians have dense integrals, so real molecules have fewer terms at
# the same size. A more compact block encoding, such as DFTHC (see the [DFTHC
# tutorial](06_dfthc_resource_estimation)), would make qubitisation cheaper still.
