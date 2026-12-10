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

"""Structures to define and dispatch phase estimation calculations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

from pydantic import model_validator
from pydantic.dataclasses import dataclass

from quiche.algorithms import (
    EstimationAlgorithm,
    SimulationAlgorithm,
    StateprepAlgorithm,
)

if TYPE_CHECKING:
    from qualtran import CompositeBloq

    from quiche.dispatch.backends import QPESpecBackend
    from quiche.simulation import QuESTRoutine


@dataclass(frozen=True)
class QPESpec:
    """
    Specification of a quantum phase estimation (QPE) calculation.

    Combines state preparation, Hamiltonian simulation and phase estimation algorithms
    into one calculation definition. Each backend then implements it through
    :meth:`generate`.

    :meth:`to_qualtran` and :meth:`to_quest` are shortcuts for the built-in Qualtran
    and QuEST backends.

    Parameters
    ----------
    stateprep : StateprepAlgorithm
        State preparation algorithm giving the initial state, which should overlap
        with the target eigenstate.
    simulation : SimulationAlgorithm
        Hamiltonian simulation algorithm giving the unitary whose phases are
        estimated.
    estimation : EstimationAlgorithm
        Phase estimation algorithm used to evaluate the phase.

    Raises
    ------
    ValueError
        If the selected algorithms aren't compatible with each other.
    """

    stateprep: StateprepAlgorithm
    simulation: SimulationAlgorithm
    estimation: EstimationAlgorithm

    @model_validator(mode="after")
    def _check_compatible(self) -> Self:
        self.stateprep.check_simulation(self.simulation)
        self.estimation.check_simulation(self.simulation)
        return self

    def generate[T](self, backend: QPESpecBackend[T]) -> T:
        """Generate the implementation of this QPESpec for the given backend."""
        return backend.generate(self)

    def to_qualtran(self) -> CompositeBloq:
        """
        Generate the Qualtran (resource-estimation backend) implementation of this spec.

        This is equivalent to calling ``spec.generate(quiche.QualtranBackend())``.

        Returns
        -------
        CompositeBloq
            A Qualtran representation of the QPE algorithm.

        Raises
        ------
        UnsupportedAlgorithmError
            If the specified algorithm is unsupported by the Qualtran backend.
        """  # ruff: ignore[docstring-extraneous-exception]
        from quiche.dispatch.backends.qualtran import QualtranBackend  # ruff: ignore[import-outside-top-level]

        return self.generate(QualtranBackend())

    def to_quest(self) -> QuESTRoutine:
        """
        Generate the QuEST (statevector simulation backend) implementation of this spec.

        This is equivalent to calling ``spec.generate(quiche.QuESTBackend())``.

        Returns
        -------
        QuESTRoutine
            A QuEST representation of the QPE algorithm.

        Raises
        ------
        UnsupportedAlgorithmError
            If the specified algorithm is unsupported by the QuEST backend.
        """  # ruff: ignore[docstring-extraneous-exception]
        from quiche.dispatch.backends.quest import QuESTBackend  # ruff: ignore[import-outside-top-level]

        return self.generate(QuESTBackend())
