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

"""Quantum phase estimation algorithms."""

from abc import ABC, abstractmethod
from math import ceil, log, log2, pi, sin, sqrt
from typing import Annotated, Literal, Self, override

from pydantic import Field, PositiveFloat, PositiveInt, validate_call
from pydantic.dataclasses import dataclass

from quiche.algorithms.simulation import SimulationAlgorithm

type Probability = Annotated[float, Field(gt=0, lt=1)]

type EstimationAlgorithm = TextbookQPE | IterativeQPE | KitaevQPE | NaiveQPE


@validate_call
def _num_bits(phase_error: PositiveFloat, failure_prob: Probability) -> int:
    """
    Get the number of bits required to resolve an arbitrary phase.

    Includes bits needed for an exactly representable phase and extra bits that
    bound the probability of an incorrectly rounded result, following
    [NielsenChuang2010]_.

    Parameters
    ----------
    phase_error : float
        Precision to which the phase should be resolved. Must be positive.
    failure_prob : float
        Maximum allowable probability that the phase is resolved incorrectly. Must lie
        in :math:`(0, 1)`.

    Returns
    -------
    int
        Number of bits required to resolve the phase.

    References
    ----------
    .. [NielsenChuang2010] M. A. Nielsen and I. L. Chuang, Quantum computation and
       quantum information, 10th anniversary edition. Cambridge: Cambridge university
       press, 2010.
    """
    num_exact = max(0, ceil(log2(1 / phase_error)))
    num_extra = ceil(log2(2 + 1 / (2 * failure_prob)))
    return num_exact + num_extra


@validate_call
def _hoeffding_bound(half_width: PositiveFloat, failure_prob: Probability) -> int:
    """
    Get the number of samples needed to estimate an expectation value.

    Applies Hoeffding's inequality to measurement outcomes in ``[-1, 1]`` (range
    sets the constant factor in the bound).

    Parameters
    ----------
    half_width : float
        Half-width of the confidence interval: the estimate lies within
        ``result±half_width`` of the true value. Must be positive.
    failure_prob : float
        Maximum allowable probability that the estimate falls outside ``±half_width``.
        Must lie in :math:`(0, 1)`.

    Returns
    -------
    int
        Number of samples required.
    """
    return max(1, ceil((2 / half_width**2) * log(2 / failure_prob)))


class _EstimationBase(ABC):
    """Interface shared by phase estimation algorithms."""

    def __str__(self) -> str:
        return type(self).__name__

    @property
    @abstractmethod
    def num_ancillas(self) -> int:
        """Number of ancillas used by the phase estimation."""

    @property
    @abstractmethod
    def powers(self) -> tuple[int, ...]:
        """Powers of the Hamiltonian simulation needed for phase estimation."""

    @classmethod  # ruff: ignore[empty-method-without-abstract-decorator]
    def check_simulation(cls, simulation: SimulationAlgorithm) -> None:
        """Raise if this estimation cannot be used with the given simulation."""

    @classmethod
    @abstractmethod
    def from_error(
        cls,
        simulation: SimulationAlgorithm,
        hamiltonian_error: PositiveFloat,
        failure_prob: Probability,
    ) -> Self:
        r"""
        Construct a phase estimation algorithm instance matching a target accuracy.

        Parameters
        ----------
        simulation : SimulationAlgorithm
            Hamiltonian simulation algorithm used with this estimation.
        hamiltonian_error : float
            Operator norm error between the simulated Hamiltonian and the Hamiltonian
            whose eigenvalue is estimated, :math:`\| \tilde H - H' \|`. Must be
            positive.
        failure_prob : float
            Maximum allowable probability that the Hamiltonian error bound is not
            achieved due to phase estimation errors. Must lie in :math:`(0, 1)`.

        Returns
        -------
        Self
            Instance sized to meet the target accuracy.
        """


@dataclass(frozen=True)
class TextbookQPE(_EstimationBase):
    """
    Textbook, multi-ancilla phase estimation with inverse QFT.

    Parameters
    ----------
    num_bits : int
        Number of estimation bits, each contributing one estimation ancilla and one
        controlled propagator power. Must be positive.
    """

    num_bits: PositiveInt

    @property
    @override
    def num_ancillas(self) -> int:
        """Number of ancillas used by the phase estimation."""
        return self.num_bits

    @property
    @override
    def powers(self) -> tuple[int, ...]:
        """Powers of the Hamiltonian simulation needed for phase estimation."""
        return tuple(2**j for j in range(self.num_bits))

    @classmethod
    @override
    @validate_call
    def from_error(
        cls,
        simulation: SimulationAlgorithm,
        hamiltonian_error: PositiveFloat,
        failure_prob: Probability,
    ) -> Self:
        r"""
        Construct a TextbookQPE instance matching a target accuracy.

        Parameters
        ----------
        simulation : SimulationAlgorithm
            Hamiltonian simulation algorithm used with this estimation.
        hamiltonian_error : float
            Operator norm error between the simulated Hamiltonian and the Hamiltonian
            whose eigenvalue is estimated, :math:`\| \tilde H - H' \|`. Must be
            positive.
        failure_prob : float
            Maximum allowable probability that the Hamiltonian error bound is not
            achieved due to phase estimation errors. Must lie in :math:`(0, 1)`.

        Returns
        -------
        TextbookQPE
            TextbookQPE instance sized to meet the target accuracy.
        """
        phase_error = hamiltonian_error / simulation.energy_phase_derivative
        return cls(num_bits=_num_bits(phase_error, failure_prob))


@dataclass(frozen=True)
class IterativeQPE(_EstimationBase):
    """
    Iterative single-ancilla phase estimation with semiclassical QFT.

    Parameters
    ----------
    num_rounds : int
        Number of estimation rounds, each a Hadamard test on the single estimation
        ancilla, with a feedback rotation angle based on the preceding rounds'
        measurement outcomes. Must be positive.
    """

    num_rounds: PositiveInt

    @property
    @override
    def num_ancillas(self) -> int:
        """Number of ancillas used by the phase estimation."""
        return 1

    @property
    @override
    def powers(self) -> tuple[int, ...]:
        """Powers of the Hamiltonian simulation needed for phase estimation."""
        return tuple(2**j for j in range(self.num_rounds))

    @classmethod
    @override
    @validate_call
    def from_error(
        cls,
        simulation: SimulationAlgorithm,
        hamiltonian_error: PositiveFloat,
        failure_prob: Probability,
    ) -> Self:
        r"""
        Construct an IterativeQPE instance matching a target accuracy.

        Parameters
        ----------
        simulation : SimulationAlgorithm
            Hamiltonian simulation algorithm used with this estimation.
        hamiltonian_error : float
            Operator norm error between the simulated Hamiltonian and the Hamiltonian
            whose eigenvalue is estimated, :math:`\| \tilde H - H' \|`. Must be
            positive.
        failure_prob : float
            Maximum allowable probability that the Hamiltonian error bound is not
            achieved due to phase estimation errors. Must lie in :math:`(0, 1)`.

        Returns
        -------
        IterativeQPE
            IterativeQPE instance sized to meet the target accuracy.
        """
        phase_error = hamiltonian_error / simulation.energy_phase_derivative
        return cls(num_rounds=_num_bits(phase_error, failure_prob))


@dataclass(frozen=True)
class KitaevQPE(_EstimationBase):
    """
    Kitaev's single-ancilla phase estimation.

    Parameters
    ----------
    num_rounds : int
        Number of estimation rounds, each a Hadamard test at a round-dependent
        propagator power. Must be positive.
    num_shots : int
        Number of individual samples needed per measurement basis. Must be positive.

    Notes
    -----
    Follows the protocol of [Kitaev1995]_ and [Kitaev2002]_.

    References
    ----------
    .. [Kitaev1995] A. Y. Kitaev, 'Quantum measurements and the Abelian Stabilizer
       Problem', Nov. 20, 1995, arXiv:quant-ph/9511026. doi:
       10.48550/arXiv.quant-ph/9511026.
    .. [Kitaev2002] A. Y. Kitaev, A. Shen, and M. N. Vyalyi, Classical and Quantum
       Computation. Graduate Studies in Mathematics, vol. 47. Providence, R.I.:
       American Mathematical Society, 2002.
    """

    num_rounds: PositiveInt
    num_shots: PositiveInt

    @property
    @override
    def num_ancillas(self) -> int:
        """Number of ancillas used by the phase estimation."""
        return 1

    @property
    @override
    def powers(self) -> tuple[int, ...]:
        """Powers of the Hamiltonian simulation needed for phase estimation."""
        return tuple(2**j for j in range(self.num_rounds))

    @classmethod
    @override
    def check_simulation(cls, simulation: SimulationAlgorithm) -> None:
        """Kitaev reconstruction needs a signed phase from every round."""
        if simulation.num_measurement_bases == 1:
            error_msg = "KitaevQPE requires a propagator with a signed phase."
            raise ValueError(error_msg)

    @classmethod
    @override
    @validate_call
    def from_error(
        cls,
        simulation: SimulationAlgorithm,
        hamiltonian_error: PositiveFloat,
        failure_prob: Probability,
    ) -> Self:
        r"""
        Construct a KitaevQPE instance matching a target accuracy.

        Parameters
        ----------
        simulation : SimulationAlgorithm
            Hamiltonian simulation algorithm used with this estimation.
        hamiltonian_error : float
            Operator norm error between the simulated Hamiltonian and the Hamiltonian
            whose eigenvalue is estimated, :math:`\| \tilde H - H' \|`. Must be
            positive.
        failure_prob : float
            Maximum allowable probability that the Hamiltonian error bound is not
            achieved due to phase estimation errors. Must lie in :math:`(0, 1)`.

        Returns
        -------
        KitaevQPE
            KitaevQPE instance sized to meet the target accuracy.
        """
        cls.check_simulation(simulation)

        phase_error = hamiltonian_error / simulation.energy_phase_derivative
        num_rounds = max(1, ceil(log2(1 / phase_error)) - 2)
        num_measurements = 2 * num_rounds  # X and Y per round

        failure_prob_per_measure = failure_prob / num_measurements
        angle_error = pi / 8  # 1/16 turn per angle
        half_width = sin(angle_error) / sqrt(2)
        num_shots = _hoeffding_bound(half_width, failure_prob_per_measure)

        return cls(num_rounds=num_rounds, num_shots=num_shots)


@dataclass(frozen=True)
class NaiveQPE(_EstimationBase):
    """
    Naive, single-ancilla phase estimation (Hadamard test).

    Parameters
    ----------
    num_shots : int
        Number of individual samples needed per measurement basis. Must be positive.
    num_bases : {1, 2}
        Number of bases that must be measured to determine the expectation value.
    """

    num_shots: PositiveInt
    num_bases: Literal[1, 2]

    @property
    @override
    def num_ancillas(self) -> int:
        """Number of ancillas used by the phase estimation."""
        return 1

    @property
    @override
    def powers(self) -> tuple[int, ...]:
        """Powers of the Hamiltonian simulation needed for phase estimation."""
        return (1,)

    @classmethod
    @override
    @validate_call
    def from_error(
        cls,
        simulation: SimulationAlgorithm,
        hamiltonian_error: PositiveFloat,
        failure_prob: Probability,
    ) -> Self:
        r"""
        Construct a NaiveQPE instance matching a target accuracy.

        Parameters
        ----------
        simulation : SimulationAlgorithm
            Hamiltonian simulation algorithm used with this estimation.
        hamiltonian_error : float
            Operator norm error between the simulated Hamiltonian and the Hamiltonian
            whose eigenvalue is estimated, :math:`\| \tilde H - H' \|`. Must be
            positive.
        failure_prob : float
            Maximum allowable probability that the Hamiltonian error bound is not
            achieved due to phase estimation errors. Must lie in :math:`(0, 1)`.

        Returns
        -------
        NaiveQPE
            NaiveQPE instance sized to meet the target accuracy.
        """
        phase_error = hamiltonian_error / simulation.energy_phase_derivative
        num_bases = simulation.num_measurement_bases
        failure_prob_per_basis = failure_prob / num_bases

        angle_error = min(2 * pi * phase_error, pi / 2)
        half_width = sin(angle_error) / sqrt(2) if num_bases == 2 else angle_error
        num_shots = _hoeffding_bound(half_width, failure_prob_per_basis)

        return cls(num_shots=num_shots, num_bases=num_bases)
