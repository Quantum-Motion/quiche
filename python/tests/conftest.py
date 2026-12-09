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

"""Common pytest fixtures and setup for test suite."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from quiche import algorithms
from quiche.chemistry import Mapping
from quiche.core import PauliSum, PauliWord

if TYPE_CHECKING:
    from quiche.bindings.quest_bindings import QuESTEnv


@pytest.fixture(scope="session")
def h2() -> PauliSum:
    """Minimal basis H2 Hamiltonian in Jordan-Wigner mapping."""
    words = (
        PauliWord(paulis=("X", "X", "Y", "Y"), qubits=(0, 1, 2, 3)),
        PauliWord(paulis=("X", "Y", "Y", "X"), qubits=(0, 1, 2, 3)),
        PauliWord(paulis=("Y", "X", "X", "Y"), qubits=(0, 1, 2, 3)),
        PauliWord(paulis=("Y", "Y", "X", "X"), qubits=(0, 1, 2, 3)),
        PauliWord(paulis=("Z", "Z"), qubits=(0, 1)),
        PauliWord(paulis=("Z", "Z"), qubits=(0, 2)),
        PauliWord(paulis=("Z", "Z"), qubits=(0, 3)),
        PauliWord(paulis=("Z", "Z"), qubits=(1, 2)),
        PauliWord(paulis=("Z", "Z"), qubits=(1, 3)),
        PauliWord(paulis=("Z", "Z"), qubits=(2, 3)),
        PauliWord(paulis=("Z",), qubits=(0,)),
        PauliWord(paulis=("Z",), qubits=(1,)),
        PauliWord(paulis=("Z",), qubits=(2,)),
        PauliWord(paulis=("Z",), qubits=(3,)),
    )

    coeffs = (
        -0.045322,
        +0.045322,
        +0.045322,
        -0.045322,
        +0.168622,
        +0.120545,
        +0.165867,
        +0.165867,
        +0.120545,
        +0.174348,
        +0.171198,
        +0.171198,
        -0.222786,
        -0.222786,
    )

    id_coeff = -0.098864

    return PauliSum(coefficients=coeffs, words=words, identity_coefficient=id_coeff)


@pytest.fixture
def path_to_dfthc_input_data() -> str:
    """Path to the DFTHC database test file."""
    return str(Path(__file__).parent / "dfthc_data" / "sq_results.db")


@pytest.fixture
def hartree_fock(h2: PauliSum) -> algorithms.BitstringStateprep:
    """Hartree-Fock stateprep fixture for H2."""
    return algorithms.BitstringStateprep.hartree_fock(
        2,
        h2.num_qubits,
        Mapping.JordanWigner,
    )


@pytest.fixture
def identity(h2: PauliSum) -> algorithms.IdentityStateprep:
    """Identity stateprep fixture for H2."""
    return algorithms.IdentityStateprep(h2.num_qubits)


@pytest.fixture
def trotter(h2: PauliSum) -> algorithms.Trotter:
    """Trotter simulation fixture for H2."""
    return algorithms.Trotter(h2, time=0.1, order=2, num_steps=5)


@pytest.fixture
def qdrift(h2: PauliSum) -> algorithms.QDRIFT:
    """QDRIFT simulation fixture for H2."""
    return algorithms.QDRIFT(h2, time=0.1, num_samples=10, seed=3)


@pytest.fixture
def qubitisation_exact(h2: PauliSum) -> algorithms.Qubitisation:
    """Qubitisation with exact rotation tree PREP fixture for H2."""
    return algorithms.Qubitisation(h2, algorithms.ExactRotationTree())


@pytest.fixture
def qubitisation_qrom(h2: PauliSum) -> algorithms.Qubitisation:
    """Qubitisation with QROM rotation tree PREP fixture for H2."""
    return algorithms.Qubitisation(h2, algorithms.QROMRotationTree(angle_bits=5))


@pytest.fixture
def qubitisation_alias(h2: PauliSum) -> algorithms.Qubitisation:
    """Qubitisation with alias sampling PREP for H2."""
    return algorithms.Qubitisation(h2, algorithms.AliasSampling(keep_bits=3))


@pytest.fixture
def textbook() -> algorithms.TextbookQPE:
    """Textbook QPE fixture."""
    return algorithms.TextbookQPE(num_bits=3)


@pytest.fixture
def iterative() -> algorithms.IterativeQPE:
    """Iterative QPE fixture."""  # ruff: ignore[non-imperative-mood]
    return algorithms.IterativeQPE(num_rounds=3)


@pytest.fixture
def kitaev() -> algorithms.KitaevQPE:
    """Kitaev QPE fixture."""
    return algorithms.KitaevQPE(num_rounds=3, num_shots=1)


@pytest.fixture
def naive() -> algorithms.NaiveQPE:
    """Naive QPE fixture."""
    return algorithms.NaiveQPE(num_shots=1, num_bases=2)


@pytest.fixture
def stateprep(request: pytest.FixtureRequest) -> algorithms.StateprepAlgorithm:
    """Fixture for named stateprep instance."""
    return request.getfixturevalue(request.param)


@pytest.fixture
def simulation(request: pytest.FixtureRequest) -> algorithms.SimulationAlgorithm:
    """Fixture for named Hamiltonian simulation instance."""
    return request.getfixturevalue(request.param)


@pytest.fixture
def estimation(request: pytest.FixtureRequest) -> algorithms.EstimationAlgorithm:
    """Fixture for named phase estimation instance."""
    return request.getfixturevalue(request.param)


@pytest.fixture(scope="session")
def quest_env() -> QuESTEnv:
    """Initialise a QuESTEnv to reuse for QuEST tests."""
    from quiche.bindings.quest_bindings import QuESTEnv  # ruff: ignore[import-outside-top-level]

    return QuESTEnv()
