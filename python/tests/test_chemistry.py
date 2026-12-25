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

"""Tests for chemistry module."""

from math import comb

import numpy as np
import pytest

from quiche.chemistry import (
    Mapping,
    get_antisymmetric_basis,
    get_bk_state,
    get_hf_state,
    get_jw_state,
    get_parity_state,
    get_qubit_state,
)


@pytest.mark.parametrize(
    ("num_electrons", "num_spin_orbitals", "error_msg"),
    [
        (-1, 1, "electrons must be non-negative"),
        (0, 0, "spin orbitals must be positive"),
        (4, 3, "electrons must not exceed number of spin orbitals"),
    ],
)
def test_get_hf_state_invalid_cases(
    num_electrons: int,
    num_spin_orbitals: int,
    error_msg: str,
):
    """Test input validation for Hartree-Fock basis state."""
    with pytest.raises(ValueError, match=error_msg):
        get_hf_state(num_electrons, num_spin_orbitals)


@pytest.mark.parametrize(
    ("num_electrons", "num_spin_orbitals", "expected"),
    [
        (1, 1, (1,)),
        (2, 5, (1, 1, 0, 0, 0)),
        (0, 3, (0, 0, 0)),
    ],
)
def test_get_hf_state_state(
    num_electrons: int, num_spin_orbitals: int, expected: tuple
):
    """Validate Hartree-Fock basis state."""
    actual = get_hf_state(num_electrons, num_spin_orbitals)
    assert actual == expected


@pytest.mark.parametrize(
    ("occupation", "expected"),
    [
        ((0, 0, 0, 0), (0, 0, 0, 0)),
        ((1, 0, 1), (1, 0, 1)),
        ((1, 1, 1, 1, 1), (1, 1, 1, 1, 1)),
        ((1, 1, 0, 1, 1, 0, 0, 1, 0), (1, 1, 0, 1, 1, 0, 0, 1, 0)),
    ],
)
def test_get_jw_state(occupation: tuple, expected: tuple):
    """Validate Jordan-Wigner basis state mapping."""
    actual = get_jw_state(occupation)
    assert actual == expected


@pytest.mark.parametrize(
    ("occupation", "expected"),
    [
        ((0, 0, 0, 0), (0, 0, 0, 0)),
        ((1, 0, 1), (1, 1, 0)),
        ((1, 1, 1, 1, 1), (1, 0, 1, 0, 1)),
        ((1, 1, 0, 1, 1, 0, 0, 1, 0), (1, 0, 0, 1, 0, 0, 0, 1, 1)),
    ],
)
def test_get_parity_state(occupation: tuple, expected: tuple):
    """Validate Parity basis state mapping."""
    actual = get_parity_state(occupation)
    assert actual == expected


@pytest.mark.parametrize(
    ("occupation", "expected"),
    [
        ((0, 0, 0, 0), (0, 0, 0, 0)),
        ((1, 0, 1), (1, 1, 1)),
        ((1, 1, 1, 1, 1), (1, 0, 1, 0, 1)),
        ((1, 1, 0, 1, 1, 0, 0, 1, 0), (1, 0, 0, 1, 1, 1, 0, 1, 0)),
    ],
)
def test_get_bk_state(occupation: tuple, expected: tuple):
    """Validate Bravyi-Kitaev basis state mapping."""
    actual = get_bk_state(occupation)
    assert actual == expected


@pytest.mark.parametrize(
    ("mapping", "expected"),
    [
        (Mapping.BravyiKitaev, (1, 1, 1)),
        (Mapping.JordanWigner, (1, 0, 1)),
        (Mapping.Parity, (1, 1, 0)),
    ],
)
def test_get_qubit_state(
    mapping: Mapping,
    expected: tuple,
):
    """Validate the generic fermion to qubit basis state mapping."""
    actual = get_qubit_state((1, 0, 1), mapping)
    assert actual == expected


def test_get_qubit_state_invalid():
    """Validate invalid inputs for the generic fermion to qubit basis state mapping."""
    with pytest.raises(AssertionError):
        get_qubit_state([0, 1, 0], "not_a_mapping")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("num_orbitals", "num_spin_up", "num_spin_down", "error_msg"),
    [
        (0, 0, 0, "orbitals must be positive"),
        (2, -1, 1, "each spin must be non-negative"),
        (2, 1, -1, "each spin must be non-negative"),
        (2, 3, 0, "each spin must not exceed number of orbitals"),
        (2, 0, 3, "each spin must not exceed number of orbitals"),
    ],
)
def test_get_antisymmetric_basis_invalid_cases(
    num_orbitals: int, num_spin_up: int, num_spin_down: int, error_msg: str
):
    """Test input validation for the antisymmetric basis."""
    with pytest.raises(ValueError, match=error_msg):
        get_antisymmetric_basis(num_orbitals, num_spin_up, num_spin_down)


def test_get_antisymmetric_basis_two_electrons():
    """Check the bases of two electrons with the same and opposite spins."""
    same_spin = get_antisymmetric_basis(2, 2, 0)
    np.testing.assert_allclose(same_spin[:, 0], np.array([0, 1, -1, 0]) / np.sqrt(2))

    opposite_spin = get_antisymmetric_basis(2, 1, 1)
    np.testing.assert_allclose(opposite_spin, np.eye(4))


@pytest.mark.parametrize(
    ("num_orbitals", "num_spin_up", "num_spin_down"),
    [(1, 0, 0), (3, 2, 1), (4, 3, 0), (3, 2, 2)],
)
def test_get_antisymmetric_basis_properties(
    num_orbitals: int, num_spin_up: int, num_spin_down: int
):
    """Check the basis is complete, orthonormal and antisymmetric within each spin."""
    num_electrons = num_spin_up + num_spin_down
    num_states = comb(num_orbitals, num_spin_up) * comb(num_orbitals, num_spin_down)

    basis = get_antisymmetric_basis(num_orbitals, num_spin_up, num_spin_down)

    assert basis.shape == (num_orbitals**num_electrons, num_states)
    np.testing.assert_allclose(basis.T @ basis, np.eye(num_states), atol=1e-12)

    registers = basis.reshape((num_orbitals,) * num_electrons + (num_states,))
    for i in range(num_electrons - 1):
        if i != num_spin_up - 1:  # skip the pair with opposite spins
            np.testing.assert_allclose(np.swapaxes(registers, i, i + 1), -registers)
