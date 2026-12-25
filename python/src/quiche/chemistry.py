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

"""Quantum chemistry related methods and transformations."""

from collections.abc import Sequence
from enum import StrEnum, auto
from itertools import combinations, permutations
from math import ceil, comb, factorial, log2, sqrt
from typing import Literal, assert_never

import numpy as np
from numpy.typing import NDArray

type BinaryTuple = tuple[Literal[0, 1], ...]


class Mapping(StrEnum):
    """Fermion-to-qubit mappings."""

    BravyiKitaev = auto()
    JordanWigner = auto()
    Parity = auto()


def get_hf_state(num_electrons: int, num_spin_orbitals: int) -> BinaryTuple:
    """
    Get the occupation basis state for a given number of electrons and spin orbitals.

    Parameters
    ----------
    num_electrons : int
        Number of electrons, and thus number of orbitals occupied in the final state.
    num_spin_orbitals : int
        Number of spin orbitals (and hence length) of the final state.

    Returns
    -------
    tuple[{0, 1}, ...]
        The HF state with the lowest ``num_electrons`` number of orbitals occupied.

    Raises
    ------
    ValueError
        If `num_electrons` is less than 0, `num_spin_orbitals` is less than 1 or
        `num_electrons` is greater than `num_spin_orbitals`.
    """
    if num_electrons < 0:
        error_msg = "Number of electrons must be non-negative."
        raise ValueError(error_msg)

    if num_spin_orbitals < 1:
        error_msg = "Number of spin orbitals must be positive."
        raise ValueError(error_msg)

    if num_electrons > num_spin_orbitals:
        error_msg = "Number of electrons must not exceed number of spin orbitals."
        raise ValueError(error_msg)

    occupation = np.zeros(num_spin_orbitals, dtype=int)
    occupation[:num_electrons] = 1

    return tuple(occupation.tolist())


def get_jw_state(occupation: Sequence[int] | NDArray[np.int_]) -> BinaryTuple:
    """
    Transform an occupation state to qubit basis with the Jordan-Wigner mapping.

    Parameters
    ----------
    occupation : Sequence[int] | ``NDArray[np.int_]``
        Occupation basis state to convert.

    Returns
    -------
    tuple[{0, 1}, ...]
        The qubit basis state resulting from the fermion-to-qubit mapping.
    """
    return tuple(np.asarray(occupation, dtype=int).tolist())


def get_parity_state(occupation: Sequence[int] | NDArray[np.int_]) -> BinaryTuple:
    """
    Transform an occupation state to qubit basis with the Parity mapping.

    Parameters
    ----------
    occupation : Sequence[int] | ``NDArray[np.int_]``
        Occupation basis state to convert.

    Returns
    -------
    tuple[{0, 1}, ...]
        The qubit basis state resulting from the fermion-to-qubit mapping.
    """
    occupation = np.asarray(occupation, dtype=int)
    parity = np.cumsum(occupation) % 2
    return tuple(parity.tolist())


def _bk_transformation_matrix(size: int) -> NDArray[np.int_]:
    """
    Construct the matrix for occupation basis to qubit basis Bravyi-Kitaev mapping.

    Parameters
    ----------
    size : int
        Size (number of orbitals/ qubits) for the transformation matrix.

    Returns
    -------
    ``NDArray[np.int_]``
        Matrix transforming from occupation basis to qubit basis.
    """
    mat = np.array([[1]], dtype=int)

    id2 = np.eye(2, dtype=int)
    for i in range(ceil(log2(size))):
        mat = np.kron(id2, mat)
        mat[-1, : 2**i] = 1

    return mat[:size, :size]


def get_bk_state(occupation: Sequence[int] | NDArray[np.int_]) -> BinaryTuple:
    """
    Transform an occupation state to qubit basis with the Bravyi-Kitaev mapping.

    Parameters
    ----------
    occupation : Sequence[int] | ``NDArray[np.int_]``
        Occupation basis state to convert.

    Returns
    -------
    tuple[{0, 1}, ...]
        The qubit basis state resulting from the fermion-to-qubit mapping.
    """
    occupation = np.asarray(occupation, dtype=int)
    mat = _bk_transformation_matrix(len(occupation))
    state = (mat @ occupation) % 2
    return tuple(state.tolist())


def get_qubit_state(
    occupation: Sequence[int] | NDArray[np.int_],
    mapping: Mapping,
) -> BinaryTuple:
    """
    Transform an occupation state to qubit basis with the given mapping.

    Parameters
    ----------
    occupation : Sequence[int] | ``NDArray[np.int_]``
        Occupation basis state to convert.
    mapping : Mapping
        Fermion-to-qubit mapping to apply.

    Returns
    -------
    tuple[{0, 1}, ...]
        The qubit basis state resulting from the fermion-to-qubit mapping.
    """
    match mapping:
        case Mapping.JordanWigner:
            return get_jw_state(occupation)
        case Mapping.BravyiKitaev:
            return get_bk_state(occupation)
        case Mapping.Parity:
            return get_parity_state(occupation)
        case _:
            assert_never(mapping)


def _single_spin_antisymmetric_basis(
    num_orbitals: int, num_electrons: int
) -> NDArray[np.float64]:
    """
    Get the Slater determinants of same-spin electrons in first quantisation.

    Parameters
    ----------
    num_orbitals : int
        Number of spatial orbitals.
    num_electrons : int
        Number of electrons, all with the same spin.

    Returns
    -------
    NDArray[np.float64]
        Real array of shape ``(D**n, comb(D, n))`` for ``n`` electrons in ``D``
        orbitals, with one normalised determinant per column.
    """
    basis = np.zeros((num_orbitals**num_electrons, comb(num_orbitals, num_electrons)))
    amplitude = 1 / sqrt(factorial(num_electrons))

    for column, occupied in enumerate(combinations(range(num_orbitals), num_electrons)):
        # `occupied` is in increasing order, so the sign of each permutation is the
        # parity of its number of inversions.
        for orbitals in permutations(occupied):
            inversions = sum(p > q for p, q in combinations(orbitals, 2))
            row = 0
            for orbital in orbitals:
                row = row * num_orbitals + orbital
            basis[row, column] = (-1) ** inversions * amplitude

    return basis


def get_antisymmetric_basis(
    num_orbitals: int, num_spin_up: int, num_spin_down: int
) -> NDArray[np.float64]:
    r"""
    Get an orthonormal basis of the physical states in first quantisation.

    The Hamiltonian is spin-free, so electrons can be assigned a fixed spin: the first
    `num_spin_up` registers hold the spin-up electrons and the rest hold the spin-down
    ones. Physical states are then antisymmetric under exchange of any two electrons
    with the same spin.

    For a first-quantised Hamiltonian matrix :math:`H` and the basis :math:`B` returned
    here, :math:`B^T H B` has the same eigenvalues as the second-quantised Hamiltonian
    restricted to the same number of spin-up and spin-down electrons.

    Parameters
    ----------
    num_orbitals : int
        Number of spatial orbitals, :math:`D`.
    num_spin_up : int
        Number of spin-up electrons, :math:`N_\uparrow`.
    num_spin_down : int
        Number of spin-down electrons, :math:`N_\downarrow`.

    Returns
    -------
    NDArray[np.float64]
        Real array of shape :math:`(D^{N_\uparrow + N_\downarrow},
        \binom{D}{N_\uparrow} \binom{D}{N_\downarrow})` with orthonormal columns. Rows
        are ordered as in :meth:`quiche.core.FirstQuantisedHamiltonian.to_matrix`.

    Raises
    ------
    ValueError
        If `num_orbitals` is less than 1, or if `num_spin_up` or `num_spin_down` is
        negative or greater than `num_orbitals`.
    """
    if num_orbitals < 1:
        error_msg = "Number of orbitals must be positive."
        raise ValueError(error_msg)

    if min(num_spin_up, num_spin_down) < 0:
        error_msg = "Number of electrons of each spin must be non-negative."
        raise ValueError(error_msg)

    if max(num_spin_up, num_spin_down) > num_orbitals:
        error_msg = (
            "Number of electrons of each spin must not exceed number of orbitals."
        )
        raise ValueError(error_msg)

    return np.kron(
        _single_spin_antisymmetric_basis(num_orbitals, num_spin_up),
        _single_spin_antisymmetric_basis(num_orbitals, num_spin_down),
    )
