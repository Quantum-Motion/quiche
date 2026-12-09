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

"""Block encoding PREP algorithms."""

from abc import ABC, abstractmethod
from math import ceil, log2, pi
from typing import Self, override

from pydantic import PositiveFloat, PositiveInt, validate_call
from pydantic.dataclasses import dataclass

from quiche.core.paulis import PauliSum

type BlockEncodingPrep = AliasSampling | ExactRotationTree | QROMRotationTree


class _BlockEncodingPrepBase(ABC):
    """Interface shared by block encoding PREP algorithms."""

    def __str__(self) -> str:
        return type(self).__name__

    @abstractmethod
    def num_ancillas(self, num_index_qubits: PositiveInt) -> int:
        """
        Get the number of ancillas used by the PREP algorithm.

        Parameters
        ----------
        num_index_qubits : int
            Width of the index register selecting each Hamiltonian term in the linear
            combination of unitaries. Must be positive.

        Returns
        -------
        int
            Number of required ancillas for the PREP.
        """

    @classmethod
    @abstractmethod
    def from_error(
        cls,
        hamiltonian: PauliSum,
        hamiltonian_error: PositiveFloat,
    ) -> Self:
        r"""
        Construct a block encoding PREP instance for a Hamiltonian given a target error.

        Parameters
        ----------
        hamiltonian : PauliSum
            The Hamiltonian to approximately prepare.
        hamiltonian_error : float
            Operator norm error between the exact Hamiltonian and the approximate
            Hamiltonian prepared, :math:`\| H - \tilde H \|`. Must be positive.

        Returns
        -------
        Self
            The PREP instance, sized to achieve the given error target.
        """


@dataclass(frozen=True)
class AliasSampling(_BlockEncodingPrepBase):
    """
    Coherent alias sampling state preparation.

    Parameters
    ----------
    keep_bits : int
        Number of bits to use for the keep register. Must be positive.
    """

    keep_bits: PositiveInt

    @override
    @validate_call
    def num_ancillas(self, num_index_qubits: PositiveInt) -> int:
        """
        Get the number of ancillas used by the PREP algorithm.

        Parameters
        ----------
        num_index_qubits : int
            Width of the index register selecting each Hamiltonian term in the linear
            combination of unitaries. Must be positive.

        Returns
        -------
        int
            Number of required ancillas for the PREP.
        """
        return 2 * self.keep_bits + num_index_qubits + 1

    @override
    @classmethod
    @validate_call
    def from_error(
        cls,
        hamiltonian: PauliSum,
        hamiltonian_error: PositiveFloat,
    ) -> Self:
        r"""
        Construct a block-encoding PREP instance for a Hamiltonian given a target error.

        Parameters
        ----------
        hamiltonian : PauliSum
            The Hamiltonian to approximately prepare.
        hamiltonian_error : float
            Operator norm error between the exact Hamiltonian and the approximate
            Hamiltonian prepared, :math:`\| H - \tilde H \|`. Must be positive.

        Returns
        -------
        AliasSampling
            The PREP instance, sized to achieve the given error target.

        Notes
        -----
        The number of keep bits follows [VonBurg2021]_.

        References
        ----------
        .. [VonBurg2021] V. von Burg et al., 'Quantum computing enhanced computational
           catalysis', Phys. Rev. Research, vol. 3, no. 3, p. 033055, Jul. 2021, doi:
           10.1103/PhysRevResearch.3.033055.
        """
        prob_l1_error = hamiltonian_error / hamiltonian.lam
        keep_bits = max(1, ceil(log2(1 / prob_l1_error)))
        return cls(keep_bits=keep_bits)


@dataclass(frozen=True)
class ExactRotationTree(_BlockEncodingPrepBase):
    """Rotation tree applying exact angles via multi-controlled rotations."""

    @override
    @validate_call
    def num_ancillas(self, num_index_qubits: PositiveInt) -> int:
        """
        Get the number of ancillas used by the PREP algorithm.

        Parameters
        ----------
        num_index_qubits : int
            Width of the index register selecting each Hamiltonian term in the linear
            combination of unitaries. Must be positive. Unused, accepted for
            compatibility with the block encoding PREP interface.

        Returns
        -------
        int
            Number of required ancillas for the PREP.
        """
        return 0

    @override
    @classmethod
    @validate_call
    def from_error(
        cls,
        hamiltonian: PauliSum,
        hamiltonian_error: PositiveFloat,
    ) -> Self:
        r"""
        Construct a block encoding PREP instance for a Hamiltonian given a target error.

        Parameters
        ----------
        hamiltonian : PauliSum
            The Hamiltonian to approximately prepare. Unused, accepted for compatibility
            with the block encoding PREP interface.
        hamiltonian_error : float
            Operator norm error between the exact Hamiltonian and the approximate
            Hamiltonian prepared, :math:`\| H - \tilde H \|`. Must be positive.
            Unused, accepted for compatibility with the block encoding PREP interface.

        Returns
        -------
        ExactRotationTree
            The PREP instance, sized to achieve the given error target.
        """
        return cls()


@dataclass(frozen=True)
class QROMRotationTree(_BlockEncodingPrepBase):
    """
    Rotation tree loading finite-precision angles via QROM and phase-gradient register.

    Parameters
    ----------
    angle_bits : int
        Number of bits used to represent each angle. Must be positive.
    """

    angle_bits: PositiveInt

    @override
    @validate_call
    def num_ancillas(self, num_index_qubits: PositiveInt) -> int:
        """
        Get the number of ancillas used by the PREP algorithm.

        Note phase-gradient ancillas are not included here (it is assumed these are
        reused and amortised throughout the algorithm).

        Parameters
        ----------
        num_index_qubits : int
            Width of the index register selecting each Hamiltonian term in the linear
            combination of unitaries. Must be positive. Unused, accepted for
            compatibility with the block encoding PREP interface.

        Returns
        -------
        int
            Number of required ancillas for the PREP.
        """
        return self.angle_bits

    @override
    @classmethod
    @validate_call
    def from_error(
        cls,
        hamiltonian: PauliSum,
        hamiltonian_error: PositiveFloat,
    ) -> Self:
        r"""
        Construct a block encoding PREP instance for a Hamiltonian given a target error.

        Parameters
        ----------
        hamiltonian : PauliSum
            The Hamiltonian to approximately prepare.
        hamiltonian_error : float
            Operator norm error between the exact Hamiltonian and the approximate
            Hamiltonian prepared, :math:`\| H - \tilde H \|`. Must be positive.

        Returns
        -------
        QROMRotationTree
            The PREP instance, sized to achieve the given error target.

        Notes
        -----
        The number of angle bits follows [Low2024]_.

        References
        ----------
        .. [Low2024] G. H. Low, V. Kliuchnikov, and L. Schaeffer, 'Trading T gates for
           dirty qubits in state preparation and unitary synthesis', Quantum, vol. 8, p.
           1375, Jun. 2024, doi: 10.22331/q-2024-06-17-1375.
        """
        num_levels = max(1, ceil(log2(hamiltonian.num_words_with_identity)))
        num_rotations = num_levels  # real QROM
        prep_op_error = hamiltonian_error / (2 * hamiltonian.lam)
        angle_bits = max(1, ceil(log2(2 * pi * num_rotations / prep_op_error)))
        return cls(angle_bits=angle_bits)
