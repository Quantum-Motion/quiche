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

from quiche.core import Errors, PauliSum, PauliWord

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
def budget() -> Errors:
    """Default error budget for test cases."""
    tot_error = 0.16
    return Errors(
        estimation=tot_error / 3,
        simulation=1.0,
        rotations=tot_error / 3,
        state_prep=tot_error / 3,
        overlap=1,
    )


@pytest.fixture(scope="session")
def quest_env() -> QuESTEnv:
    """Initialise a QuESTEnv to reuse for QuEST tests."""
    from quiche.bindings.quest_bindings import QuESTEnv  # ruff: ignore[import-outside-top-level]

    return QuESTEnv()
