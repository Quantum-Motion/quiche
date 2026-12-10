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

"""Hamiltonian simulation algorithms."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from math import ceil, cos, exp, log2, pi
from typing import ClassVar, Literal, Self, override

from pydantic import PositiveFloat, PositiveInt, field_validator, validate_call
from pydantic.dataclasses import dataclass

from quiche.algorithms.block_encoding_prep import BlockEncodingPrep
from quiche.core.paulis import PauliSum

type SimulationAlgorithm = Trotter | QDRIFT | Qubitisation


def max_unaliased_time(hamiltonian: PauliSum) -> float:
    """Get the largest evolution time for which no eigenphase wraps around."""
    return pi / hamiltonian.lam


class _SimulationBase(ABC):
    """Interface shared by Hamiltonian simulation algorithms."""

    def __str__(self) -> str:
        return type(self).__name__

    @property
    @abstractmethod
    def num_measurement_bases(self) -> Literal[1, 2]:
        """
        Number of Hadamard-test measurement bases needed to recover the phase.

        Two for sign and magnitude, one for magnitude only.
        """

    @property
    @abstractmethod
    def num_ancillas(self) -> int:
        """Number of ancillas used by the Hamiltonian simulation."""

    @abstractmethod
    def phase_to_energy(self, phase: float) -> float:
        """Convert a phase from this propagator into an energy."""

    @property
    @abstractmethod
    def energy_phase_derivative(self) -> float:
        r"""
        Maximum magnitude of the derivative of energy w.r.t. phase.

        Corresponds to :math:`\max_\phi |dE/d\phi|` for this propagator's phase to
        energy map.
        """


@dataclass(frozen=True)
class Trotter(_SimulationBase):
    """
    Trotterised Hamiltonian simulation.

    Parameters
    ----------
    hamiltonian : PauliSum
        Hamiltonian to simulate.
    time : float
        Total evolution time. Must be positive.
    order : int
        Order of the Trotter product formula. Must be 1 or a positive even integer.
    num_steps : int
        Number of Trotter steps the evolution is split into. Must be positive.

    Attributes
    ----------
    num_measurement_bases : {1, 2}
        Trotter energies are linear in phase, so both sign and magnitude are required.
    """

    hamiltonian: PauliSum
    time: PositiveFloat
    order: PositiveInt
    num_steps: PositiveInt

    num_measurement_bases: ClassVar[Literal[1, 2]] = 2

    @field_validator("order")
    @classmethod
    def _check_order(cls, order: int) -> int:
        """Trotter product formulas only exist for order 1 and even orders."""
        if order > 1 and order % 2:
            error_msg = "Trotter order must be 1 or even."
            raise ValueError(error_msg)
        return order

    @property
    @override
    def num_ancillas(self) -> int:
        """Number of ancillas used by the Hamiltonian simulation."""
        return 0

    @classmethod
    @validate_call
    def from_error(
        cls,
        hamiltonian: PauliSum,
        time: PositiveFloat,
        order: PositiveInt,
        hamiltonian_error: PositiveFloat,
    ) -> Self:
        r"""
        Construct a Trotter instance for a Hamiltonian given a target error.

        Parameters
        ----------
        hamiltonian : PauliSum
            Hamiltonian to simulate.
        time : float
            Total evolution time. Must be positive.
        order : int
            Order of the Trotter product formula. Must be 1 or a positive even integer.
        hamiltonian_error : float
            Operator norm error between the exact Hamiltonian and the approximate
            Hamiltonian, :math:`\| H - \tilde H \|`. Must be positive.

        Returns
        -------
        Trotter
            The Trotter instance, sized to achieve the given error target.

        Notes
        -----
        This is only a big-O estimate from the Hamiltonian one-norm [Childs2021]_,
        rather than a strict inequality. It is expected to be very loose for generic
        chemical systems.

        References
        ----------
        .. [Childs2021] A. M. Childs, Y. Su, M. C. Tran, N. Wiebe, and S. Zhu, 'Theory
           of Trotter Error with Commutator Scaling', Phys. Rev. X, vol. 11, no. 1, p.
           011020, Feb. 2021, doi: 10.1103/PhysRevX.11.011020.
        """
        alpha = hamiltonian.without_identity().lam ** (order + 1)
        num_steps = ceil(time * (alpha / hamiltonian_error) ** (1 / order))
        return cls(hamiltonian=hamiltonian, time=time, order=order, num_steps=num_steps)

    @override
    def phase_to_energy(self, phase: float) -> float:
        """Convert a phase from this propagator into an energy."""
        return phase * (2 * pi / self.time)

    @property
    @override
    def energy_phase_derivative(self) -> float:
        """Maximum magnitude of the derivative of energy w.r.t. phase."""
        return 2 * pi / self.time


@dataclass(frozen=True)
class QDRIFT(_SimulationBase):
    """
    QDRIFT Hamiltonian simulation.

    Parameters
    ----------
    hamiltonian : PauliSum
        Hamiltonian to simulate.
    time : float
        Total evolution time. Must be positive.
    num_samples : int
        Number of randomised samples the evolution is split into. Must be positive.
    seed : int
        Seed used for random sampling.

    Attributes
    ----------
    num_measurement_bases : {1, 2}
        QDRIFT energies are linear in phase, so both sign and magnitude are required.
    """

    hamiltonian: PauliSum
    time: PositiveFloat
    num_samples: PositiveInt
    seed: PositiveInt

    num_measurement_bases: ClassVar[Literal[1, 2]] = 2

    @property
    @override
    def num_ancillas(self) -> int:
        """Number of ancillas used by the Hamiltonian simulation."""
        return 0

    @validate_call
    def failure_prob(self, powers: Sequence[PositiveInt]) -> float:
        """
        Get the failure probability bound from the application of a QDRIFT channel.

        Parameters
        ----------
        powers : Sequence[int]
            Powers of the propagator to be applied in the QPE calculation. Each must be
            positive.

        Returns
        -------
        float
            Upper bound on the overall failure probability from QDRIFT.

        Notes
        -----
        The approximation error and failure probability analysis follows
        [Campbell2019]_.

        References
        ----------
        .. [Campbell2019] E. Campbell, 'Random Compiler for Fast Hamiltonian
           Simulation', Phys. Rev. Lett., vol. 123, no. 7, p. 070503, Aug. 2019, doi:
           10.1103/PhysRevLett.123.070503.
        """
        lam = self.hamiltonian.without_identity().lam
        base_error = 2 * (lam * self.time) ** 2 / self.num_samples
        base_error *= exp(2 * lam * self.time / self.num_samples)
        return base_error * sum(powers)

    @override
    def phase_to_energy(self, phase: float) -> float:
        """Convert a phase from this propagator into an energy."""
        return phase * (2 * pi / self.time)

    @property
    @override
    def energy_phase_derivative(self) -> float:
        """Maximum magnitude of the derivative of energy w.r.t. phase."""
        return 2 * pi / self.time


@dataclass(frozen=True)
class Qubitisation(_SimulationBase):
    """
    Qubitised Hamiltonian propagator.

    Parameters
    ----------
    hamiltonian : PauliSum
        Hamiltonian to simulate.
    prep : BlockEncodingPrep
        Block encoding PREP algorithm.

    Attributes
    ----------
    num_measurement_bases : {1, 2}
        Qubitisation energies require only the magnitude of the phase.
    """

    hamiltonian: PauliSum
    prep: BlockEncodingPrep

    num_measurement_bases: ClassVar[Literal[1, 2]] = 1

    @override
    def __str__(self) -> str:
        return f"{type(self).__name__}({self.prep})"

    @property
    def num_index_ancillas(self) -> int:
        """Number of ancillas used to specify each term index in the sum."""
        return max(1, ceil(log2(self.hamiltonian.num_words_with_identity)))

    @property
    def num_prep_ancillas(self) -> int:
        """Number of ancillas used to implement the PREP oracle."""
        return self.prep.num_ancillas(self.num_index_ancillas)

    @property
    @override
    def num_ancillas(self) -> int:
        """Number of ancillas used by the block encoding."""
        return self.num_index_ancillas + self.num_prep_ancillas

    @classmethod
    @validate_call
    def from_error(
        cls,
        hamiltonian: PauliSum,
        prep: type[BlockEncodingPrep],
        hamiltonian_error: PositiveFloat,
    ) -> Self:
        r"""
        Construct a Qubitisation instance for a Hamiltonian given a target error.

        Equivalent to the default Qubitisation constructor with a ``BlockEncodingPrep``
        instance constructed with ``from_error``.

        Parameters
        ----------
        hamiltonian : PauliSum
            Hamiltonian to simulate.
        prep : type[BlockEncodingPrep]
            Block encoding PREP algorithm to use.
        hamiltonian_error : float
            Operator norm error between the exact Hamiltonian and the approximate
            Hamiltonian, :math:`\| H - \tilde H \|`. Must be positive.

        Returns
        -------
        Qubitisation
            The Qubitisation instance, sized to achieve the given error target.
        """
        return cls(
            hamiltonian=hamiltonian,
            prep=prep.from_error(hamiltonian, hamiltonian_error),
        )

    @override
    def phase_to_energy(self, phase: float) -> float:
        """Convert a phase from this propagator into an energy."""
        return cos(phase * 2 * pi) * self.hamiltonian.lam

    @property
    @override
    def energy_phase_derivative(self) -> float:
        """Maximum magnitude of the derivative of energy w.r.t. phase."""
        return 2 * pi * self.hamiltonian.lam
