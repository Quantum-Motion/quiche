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
# # Quickstart
#
# This page walks through a complete QUICHE calculation from loading a Hamiltonian, to
# setting up the phase estimation calculation, and finally dispatching to both backends.

# %% [markdown]
# This example uses the `H2.hdf5` dataset from [Hamlib](https://arxiv.org/abs/2306.13126),
# which is downloaded below if it isn't already present.

# %%
import urllib.request
import zipfile
from pathlib import Path

URL = "https://portal.nersc.gov/cfs/m888/dcamps/hamlib/chemistry/electronic/standard/H2.zip"
if not Path("H2.hdf5").exists():
    urllib.request.urlretrieve(URL, "H2.zip")
    with zipfile.ZipFile("H2.zip") as file:
        file.extract("H2.hdf5")

# %% [markdown]
# ## 1. Load a Hamiltonian
#
# QUICHE can open Hamiltonians from the [Hamlib](https://portal.nersc.gov/cfs/m888/dcamps/hamlib/)
# library and parse them into a {py:class}`~quiche.core.paulis.PauliSum`.


# %%
from quiche.io import hamlib

raw_data = hamlib.read_dataset("H2.hdf5", "ham_JW-4")
paulis = hamlib.parse(raw_data)

print(paulis.num_qubits, paulis.num_words, paulis.lam)

# %% [markdown]
# ## 2. Specify the calculation
#
# A calculation is built from three subroutines in `quiche.algorithms`: the initial
# state, the Hamiltonian simulation and the phase estimation. The simulation and phase
# estimation can be built from its parameters directly, or sized for a target error with
# `from_error`.
#
# An initial state, such as a Hartree-Fock state, can be set:

# %%
from quiche.algorithms import BitstringStateprep
from quiche.chemistry import Mapping

hf = BitstringStateprep.hartree_fock(
    num_electrons=2,
    num_spin_orbitals=4,
    mapping=Mapping.JordanWigner,
)

# %% [markdown]
# Qubitisation is sized for a Hamiltonian error of 10 mHa, and textbook QPE for a
# further 10 mHa with a 10% failure probability. Phase estimation takes the simulation
# as input, since converting an energy error into a phase error depends on it.

# %%
from quiche.algorithms import QROMRotationTree, Qubitisation, TextbookQPE

qubitisation = Qubitisation.from_error(paulis, QROMRotationTree, hamiltonian_error=1e-2)
textbook = TextbookQPE.from_error(
    qubitisation,
    hamiltonian_error=1e-2,
    failure_prob=0.1,
)

# %% [markdown]
# {py:class}`~quiche.dispatch.qpespec.QPESpec` brings everything together defining the
# complete phase estimation calculation.

# %%
from quiche.dispatch import QPESpec

spec = QPESpec(hf, qubitisation, textbook)

# %% [markdown]
# ## 3. Estimate resources
#
# {py:class}`~quiche.dispatch.backends.qualtran.QualtranBackend` compiles the algorithm
# into a Qualtran
# [`CompositeBloq`](https://qualtran.readthedocs.io/en/latest/reference/qualtran/CompositeBloq.html)
# which can be costed:

# %%
from quiche.resources.logical import logical_gate_resources, logical_qubit_resources

bloq = spec.to_qualtran()

print("Qubit count:", logical_qubit_resources(bloq))
print("Logical resources:", logical_gate_resources(bloq))

# %% [markdown]
# Rotations can be converted into T gates for a given total synthesis error:

# %%
from quiche.resources.logical import logical_rotations_to_tgates

gates = logical_gate_resources(bloq)
print(logical_rotations_to_tgates(gates, total_error=1e-3, rotation_synthesis="direct"))

# %% [markdown]
# The algorithm can also be visualised by drawing the `bloq`. Note that this requires
# [Graphviz](https://graphviz.org/download/) to be installed.

# %%
from qualtran.drawing import show_bloq

show_bloq(bloq)

# %% [markdown]
# Each [bloq](https://qualtran.readthedocs.io/en/latest/_infra/Bloqs-Tutorial.html)
# decomposes into smaller ones; `flatten_once` expands them one level:

# %%
show_bloq(bloq.flatten_once())

# %% [markdown]
# ## 4. Simulate
#
# Similarly, {py:class}`~quiche.dispatch.backends.quest.QuESTBackend` generates a
# {py:class}`~quiche.simulation.routine.QuESTRoutine` from a QPE specification, for
# QuEST to execute.

# %%
from quiche.algorithms import KitaevQPE, Trotter
from quiche.algorithms.simulation import max_unaliased_time
from quiche.bindings.quest_bindings import QuESTEnv

trotter = Trotter.from_error(
    paulis,
    time=max_unaliased_time(paulis),
    order=2,
    hamiltonian_error=1e-2,
)
kitaev = KitaevQPE.from_error(trotter, hamiltonian_error=1e-2, failure_prob=0.1)

routine = QPESpec(hf, trotter, kitaev).to_quest()

with QuESTEnv():
    phase = routine.run()

energy = trotter.phase_to_energy(phase)

print(f"Phase: {phase:.5f}")
print(f"Energy: {energy:.5f} Ha")

# %% [markdown]
# `run()` allocates a fresh `Qureg` sized to the routine's register layout, executes it,
# and returns the estimated phase. `phase_to_energy` converts it into an energy for the
# chosen simulation; for Trotterisation, this rescales it by $2\pi/t$.

# %% [markdown]
# ## Next steps
#
# The [tutorials](../tutorials) go through each step in more depth, starting with
# [loading Hamiltonians](01_loading_hamiltonians).
