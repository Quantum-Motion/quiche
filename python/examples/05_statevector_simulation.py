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
# # 5. State-vector simulation
#
# In the previous tutorial, we estimated the fault-tolerant resources of quantum phase
# estimation (QPE) with the Qualtran backend. In this tutorial, we dispatch the same
# `QPESpec` calculations to the QuEST backend instead. QuEST runs a state-vector
# simulation of the circuit, so we can check that each method actually recovers the
# correct energy, and measure how expensive each method is to simulate on a classical
# computer.

# %% [markdown]
# ## 5.1. Methods available in the QuEST backend
#
# This tutorial compares two of the phase estimation algorithms supported by the QuEST
# backend:
#
# - **Textbook QPE** (`TextbookQPE`): Uses a register of $m$ ancilla
# qubits, applies controlled $U^{2^k}$ from the $k$-th ancilla, and reads out the phase
# with an inverse quantum Fourier transform. We take the most likely outcome of the
# ancilla register.
# - **Kitaev QPE** (`KitaevQPE`): Uses a single ancilla qubit and estimates
# the phase one bit at a time over $m$ rounds, from the expectation values $\langle X
# \rangle$ and $\langle Y \rangle$ of the ancilla. It applies the same controlled
# $U^{2^k}$ operations as textbook QPE, but needs $m - 1$ fewer qubits.
#
# Both algorithms work with Trotterisation and QDRIFT. Qubitisation is currently only
# available with textbook QPE. See the previous tutorial for a description of the three
# simulation methods.
#
# The way we convert the measured phase $\phi \in [-1/2, 1/2)$ into an energy depends on
# the simulation method:
#
# - **Trotterisation and QDRIFT** approximate $U = e^{-iHt}$ with $t = \pi/\lambda$, so
# the energy is $E = 2\pi\phi/t$.
# - **Qubitisation** builds a walk operator with eigenphases $\pm\arccos(E/\lambda)$, so
# the energy is $E = \lambda\cos(2\pi\phi)$.

# %% [markdown]
# ## 5.2. Setup
#
# We use the minimal-basis hydrogen molecule ($\mathrm{H}_2$, 2 spatial orbitals, 4
# qubits) from [01_loading_hamiltonians.py](01_loading_hamiltonians), generated using
# ORCA with the STO-3G basis set, as our test system, with the Jordan-Wigner mapping and
# the Hartree-Fock (HF) initial state. We compare five (QPE, simulation) combinations
# supported by the QuEST backend.
#
# A state-vector simulation stores $2^n$ complex amplitudes for $n$ qubits, so the cost
# grows quickly with the number of qubits and gates. We therefore keep the number of
# phase bits small in order to keep this tutorial quick.

# %%
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from quiche import QPESpec
from quiche.algorithms import (
    QDRIFT,
    BitstringStateprep,
    EstimationAlgorithm,
    ExactRotationTree,
    KitaevQPE,
    Qubitisation,
    SimulationAlgorithm,
    TextbookQPE,
    Trotter,
)
from quiche.algorithms.simulation import max_unaliased_time
from quiche.bindings.quest_bindings import QuESTEnv
from quiche.chemistry import Mapping
from quiche.core import PauliSum
from quiche.io import fcidump

# Fixed settings for the whole study.
MAPPING = Mapping.JordanWigner
SEED = 1
CHEMICAL_ACCURACY = 1.6e-3  # Hartree

# Initialise QuEST environment with multithreading disabled
# (counterproductive with statevectors this small)
QUEST_ENV = QuESTEnv(multithreaded=False)

# (QPE, simulation) combinations compared in this tutorial.
METHODS = [
    (TextbookQPE, Trotter),
    (TextbookQPE, QDRIFT),
    (TextbookQPE, Qubitisation),
    (KitaevQPE, Trotter),
    (KitaevQPE, QDRIFT),
]

# Colour and marker by simulation method, line style by QPE algorithm.
COLORS = {Trotter: "tab:blue", QDRIFT: "tab:orange", Qubitisation: "tab:green"}
MARKERS = {Trotter: "o", QDRIFT: "s", Qubitisation: "^"}
LINESTYLES = {TextbookQPE: "-", KitaevQPE: "--"}

# %%
# Load the H2 Hamiltonian (ORCA, STO-3G) and map it to qubits.
FCIDUMP = """
&FCI NORB= 2,NELEC= 2,MS2= 0,
 ORBSYM=1,1,
 ISYM= 1,
&END
    0.714139282456140   0 0 0 0
   -1.252705257753715   1 1 0 0
   -0.475697705661824   2 2 0 0
    0.674565096014104   1 1 1 1
    0.181266416982487   2 1 2 1
    0.663537594129644   2 2 1 1
    0.697467384335182   2 2 2 2
"""

sq_ham = fcidump.parse(FCIDUMP)
h2 = sq_ham.to_qubit_hamiltonian(mapping=MAPPING)
h2_hf = BitstringStateprep.hartree_fock(
    num_electrons=sq_ham.num_electrons,
    num_spin_orbitals=h2.num_qubits,
    mapping=MAPPING,
)

print("Number of qubits:", h2.num_qubits)
print("Number of Pauli terms:", h2.num_words)
print("1-norm:", h2.lam)

time = max_unaliased_time(h2)
SIMULATIONS = {
    Trotter: Trotter(h2, time, order=2, num_steps=50),
    QDRIFT: QDRIFT(h2, time, num_samples=2000, seed=SEED),
    Qubitisation: Qubitisation(h2, ExactRotationTree()),
}


# %% [markdown]
# To measure the accuracy of each method, we need the exact energy. We diagonalise the
# Hamiltonian matrix restricted to basis states with the correct number of electrons;
# the Jordan-Wigner mapping conserves the number of 1s in the bitstring. QPE projects
# the initial state onto an eigenstate with probability equal to their overlap, so we
# also compute the overlap of the HF state with each eigenstate.


# %%
def exact_spectrum(
    ham: PauliSum,
    hf: BitstringStateprep,
    num_electrons: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues in the HF electron-number sector and their overlaps with HF."""
    n = ham.num_qubits

    # to_matrix() puts qubit 0 in the most significant bit.
    hf_index = sum(b << (n - 1 - i) for i, b in enumerate(hf.bitstring))

    sector = [i for i in range(2**n) if i.bit_count() == num_electrons]
    matrix = ham.to_matrix()[np.ix_(sector, sector)]
    energies, states = np.linalg.eigh(matrix)
    overlaps = np.abs(states[sector.index(hf_index), :]) ** 2
    return energies, overlaps


h2_energies, h2_overlaps = exact_spectrum(h2, h2_hf, sq_ham.num_electrons)
h2_exact = h2_energies[0]
print(f"Exact ground state energy: {h2_exact:.6f} Ha")
print(f"HF overlap with the ground state: {h2_overlaps[0]:.4f}")


# %% [markdown]
# ## 5.3. Metrics
#
# For each calculation, we build the QuEST routine with `QPESpec.to_quest()`, run it on
# a fresh `Qureg`, and record:
#
# - **Energy error**: $|E_{\mathrm{QPE}} - E_{\mathrm{exact}}|$, compared with chemical
# accuracy ($1.6\times10^{-3}$ Ha).
# - **Simulated qubits** and **state-vector memory**: QuEST stores $2^n$
# double-precision complex amplitudes, i.e. $16 \times 2^n$ bytes.


# %%
def run_qpe(
    estimation: EstimationAlgorithm,
    simulation: SimulationAlgorithm,
) -> dict[str, Any]:
    """Run a QPE calculation in QuEST and return the energy and simulation cost."""
    routine = QPESpec(h2_hf, simulation, estimation).to_quest()

    num_qubits = routine.num_qubits
    phase = routine.run()

    return {
        "qpe": type(estimation).__name__,
        "simulation": type(simulation).__name__,
        "phase_bits": len(estimation.powers),  # bits for textbook, rounds for Kitaev
        "qubits": num_qubits,
        "memory_mb": 16 * 2**num_qubits / 2**20,
        "energy": simulation.phase_to_energy(phase),
    }


def plot_methods(
    df: pd.DataFrame, x: str, metrics: list[tuple[str, str, bool]], xlabel: str
) -> tuple[Figure, np.ndarray]:
    """Plot each metric against x, with one line per (QPE, simulation) method."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.2))
    for ax, (metric, label, logy) in zip(axes, metrics, strict=True):
        for qpe, simulation in METHODS:
            group = df[
                (df["qpe"] == qpe.__name__) & (df["simulation"] == simulation.__name__)
            ]
            ax.plot(
                group[x],
                group[metric],
                label=f"{qpe.__name__} + {simulation.__name__}",
                color=COLORS[simulation],
                marker=MARKERS[simulation],
                linestyle=LINESTYLES[qpe],
            )
        ax.set_xticks(sorted(df[x].unique()))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(label)
        if logy:
            ax.set_yscale("log")
        ax.grid(visible=True, which="major", alpha=0.3)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=len(METHODS)
    )
    return fig, axes


# %% [markdown]
# ## 5.4. Accuracy and cost vs. phase precision
#
# First, we run every method on $\mathrm{H}_2$ with an increasing number of phase bits
# $m$, set as `num_bits` for `TextbookQPE` and `num_rounds` for `KitaevQPE`.

# %%
ESTIMATIONS = {
    TextbookQPE: lambda m: TextbookQPE(num_bits=m),
    KitaevQPE: lambda m: KitaevQPE(num_rounds=m, num_shots=1),
}

rows = []
for num_bits in (6, 7, 8):
    for qpe, simulation in METHODS:
        rows.append(run_qpe(ESTIMATIONS[qpe](num_bits), SIMULATIONS[simulation]))

df_bits = pd.DataFrame(rows)
df_bits["error"] = (df_bits["energy"] - h2_exact).abs()
df_bits.set_index(["phase_bits", "qpe", "simulation"])

# %%
fig, axes = plot_methods(
    df_bits,
    x="phase_bits",
    xlabel="Phase bits $m$",
    metrics=[
        ("error", "Energy error (Ha)", True),
        ("qubits", "Simulated qubits", False),
    ],
)
chem = axes[0].axhline(CHEMICAL_ACCURACY, color="grey", linestyle=":")
axes[0].legend([chem], ["Chemical accuracy"])
fig.suptitle(r"H$_2$: accuracy and cost vs. phase precision", y=1.03)
plt.show()

# %% [markdown]
# A few things to notice:
#
# - **Textbook QPE is limited by its phase grid.** Reading out a single $m$-bit outcome
# rounds the phase to a multiple of $2^{-m}$. For Trotterisation and QDRIFT, this is an
# energy grid with spacing $2\lambda/2^m$: about $0.062$ Ha at $m = 6$ and $0.016$ Ha
# at $m = 8$. Both methods often round to the same grid point and give the same energy,
# so their lines overlap. Neither reaches chemical accuracy by $m = 8$.
# - **Qubitisation** has no simulation error, but its energy $E = \lambda\cos(2\pi\phi)$
# makes the energy grid about $\pi\sin(2\pi\phi) \approx 2.6$ times coarser for
# $\mathrm{H}_2$. That's why its error drops in steps.
# - **Kitaev QPE** is far more accurate here. The QuEST backend computes $\langle
# X\rangle$ and $\langle Y\rangle$ exactly from the state-vector, so the phase estimate
# isn't rounded to a grid. The Kitaev + Trotter error of $6\times10^{-5}$ to
# $8\times10^{-5}$ Ha is the actual Trotter error, at 50 steps.
# Kitaev + QDRIFT is less accurate, because each power of $U$ uses a fresh random sample
# of terms. On real hardware, these expectation values would be estimated from a finite
# number of measurement shots, so the Kitaev results are optimistic.
# - **Qubits set the cost of a state-vector simulation**, since each one doubles the
# state-vector. Textbook QPE adds one ancilla per phase bit ($2^{10}$ to $2^{12}$
# amplitudes here), qubitisation adds 4 index qubits, and Kitaev QPE always uses 5
# qubits ($2^5$ amplitudes).

# %% [markdown]
# ## 5.5. Takeaways
#
# - **On a classical simulator, qubits are the scarce resource.** Every extra qubit
# doubles the state-vector, and with it the memory. In contrast, the fault-tolerant
# estimates in the previous tutorial were dominated by T gates.
# - **Kitaev QPE** needs the fewest qubits and, in this backend, is the most accurate
# way to check a Hamiltonian or a simulation method. Keep in mind that its accuracy is
# optimistic, because the expectation values are computed exactly.
# - **Qubitisation** needs the fewest gates, consistent with the resource estimates, but
# its index qubits limit the system sizes we can simulate.
# - **With textbook QPE, phase precision dominates the accuracy at these sizes.**
# Reaching chemical accuracy for $\mathrm{H}_2$ needs $m \geq 10$, and each extra bit
# adds a qubit.
