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

"""Tests for dispatch module."""

import pytest
from qualtran import CompositeBloq

from quiche import algorithms
from quiche.dispatch import QPESpec
from quiche.dispatch.backends import UnsupportedAlgorithmError
from quiche.resources import logical_gate_resources


class TestQPESpec:
    """Test QPESpec class."""

    def test_incompatible_stateprep_simulation(self, trotter: algorithms.Trotter):
        stateprep = algorithms.IdentityStateprep(trotter.hamiltonian.num_qubits + 1)
        with pytest.raises(ValueError, match="but the Hamiltonian simulation acts on"):
            QPESpec(stateprep, trotter, algorithms.TextbookQPE(num_bits=3))

    def test_incompatible_estimation_simulation(
        self,
        hartree_fock: algorithms.BitstringStateprep,
        qubitisation_exact: algorithms.Qubitisation,
        kitaev: algorithms.KitaevQPE,
    ):
        with pytest.raises(
            ValueError,
            match="requires a propagator with a signed phase",
        ):
            QPESpec(hartree_fock, qubitisation_exact, kitaev)


class TestQualtranBackend:
    """Test QualtranBackend class."""

    @pytest.mark.parametrize("stateprep", ["hartree_fock", "identity"], indirect=True)
    @pytest.mark.parametrize(
        "simulation",
        ["trotter", "qdrift", "qubitisation_qrom"],
        indirect=True,
    )
    def test_supported(
        self,
        stateprep: algorithms.StateprepAlgorithm,
        simulation: algorithms.SimulationAlgorithm,
        textbook: algorithms.TextbookQPE,
    ):
        bloq = QPESpec(stateprep, simulation, textbook).to_qualtran()
        assert isinstance(bloq, CompositeBloq)
        logical_gate_resources(bloq)

    @pytest.mark.parametrize(
        ("estimation", "simulation"),
        [
            ("iterative", "trotter"),
            ("kitaev", "trotter"),
            ("naive", "qdrift"),
            ("textbook", "qubitisation_exact"),
            ("textbook", "qubitisation_alias"),
        ],
        indirect=True,
    )
    def test_unsupported(
        self,
        hartree_fock: algorithms.BitstringStateprep,
        simulation: algorithms.SimulationAlgorithm,
        estimation: algorithms.EstimationAlgorithm,
    ):
        spec = QPESpec(hartree_fock, simulation, estimation)
        with pytest.raises(
            UnsupportedAlgorithmError,
            match="not available in QualtranBackend",
        ):
            spec.to_qualtran()


@pytest.mark.usefixtures("quest_env")
class TestQuESTBackend:
    """Test QuESTBackend class."""

    @pytest.mark.parametrize("stateprep", ["hartree_fock", "identity"], indirect=True)
    @pytest.mark.parametrize(
        ("estimation", "simulation"),
        [
            ("kitaev", "trotter"),
            ("kitaev", "qdrift"),
            ("naive", "trotter"),
            ("naive", "qdrift"),
            ("textbook", "trotter"),
            ("textbook", "qdrift"),
            ("textbook", "qubitisation_exact"),
        ],
        indirect=True,
    )
    def test_supported(
        self,
        stateprep: algorithms.StateprepAlgorithm,
        simulation: algorithms.SimulationAlgorithm,
        estimation: algorithms.EstimationAlgorithm,
    ):
        phase = QPESpec(stateprep, simulation, estimation).to_quest().run()
        assert phase is not None
        assert -0.5 <= phase <= 0.5

    @pytest.mark.parametrize(
        ("estimation", "simulation"),
        [
            ("iterative", "trotter"),
            ("naive", "qubitisation_exact"),
            ("textbook", "qubitisation_qrom"),
            ("textbook", "qubitisation_alias"),
        ],
        indirect=True,
    )
    def test_unsupported(
        self,
        hartree_fock: algorithms.BitstringStateprep,
        simulation: algorithms.SimulationAlgorithm,
        estimation: algorithms.EstimationAlgorithm,
    ):
        spec = QPESpec(hartree_fock, simulation, estimation)
        with pytest.raises(
            UnsupportedAlgorithmError,
            match="not available in QuESTBackend",
        ):
            spec.to_quest()
