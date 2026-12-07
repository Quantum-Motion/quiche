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

"""Tests for phase estimation algorithms."""

from itertools import pairwise

import pytest

from quiche import algorithms
from quiche.algorithms.estimation import IterativeQPE, KitaevQPE, NaiveQPE, TextbookQPE

ERRORS = (1.0, 1e-1, 1e-2, 1e-3)
FAILURE_PROBS = (0.5, 1e-1, 1e-2, 1e-3)


class TestIterativeQPE:
    """Test IterativeQPE class."""

    @pytest.mark.parametrize("num_rounds", [1, 4])
    def test_properties(self, num_rounds: int):
        qpe = IterativeQPE(num_rounds)
        assert qpe.num_ancillas == 1
        assert qpe.powers == tuple(2**j for j in range(num_rounds))

    @pytest.mark.parametrize(
        "simulation", ["trotter", "qubitisation_exact"], indirect=True
    )
    def test_from_error(self, simulation: algorithms.SimulationAlgorithm):
        by_error = [IterativeQPE.from_error(simulation, e, 0.1) for e in ERRORS]
        by_error_rounds = [qpe.num_rounds for qpe in by_error]
        assert all(a < b for a, b in pairwise(by_error_rounds))

        by_prob = [IterativeQPE.from_error(simulation, 0.1, p) for p in FAILURE_PROBS]
        by_prob_rounds = [qpe.num_rounds for qpe in by_prob]
        assert all(a < b for a, b in pairwise(by_prob_rounds))

    @pytest.mark.parametrize("num_rounds", [0, -2])
    def test_invalid_num_rounds(self, num_rounds: int):
        with pytest.raises(ValueError, match="greater than 0"):
            IterativeQPE(num_rounds)


class TestKitaevQPE:
    """Test KitaevQPE class."""

    def test_properties(self):
        qpe = KitaevQPE(num_rounds=3, num_shots=10)
        assert qpe.num_ancillas == 1
        assert qpe.powers == (1, 2, 4)

    @pytest.mark.parametrize("simulation", ["trotter", "qdrift"], indirect=True)
    def test_from_error(self, simulation: algorithms.SimulationAlgorithm):
        by_error = [KitaevQPE.from_error(simulation, e, 0.1) for e in ERRORS]
        by_error_rounds = [qpe.num_rounds for qpe in by_error]
        assert all(a < b for a, b in pairwise(by_error_rounds))

        by_prob = [KitaevQPE.from_error(simulation, 0.1, p) for p in FAILURE_PROBS]
        by_prob_shots = [qpe.num_shots for qpe in by_prob]
        assert all(a < b for a, b in pairwise(by_prob_shots))

    def test_from_error_unsigned_phase(
        self, qubitisation_exact: algorithms.Qubitisation
    ):
        with pytest.raises(ValueError, match="requires a propagator with a signed"):
            KitaevQPE.from_error(qubitisation_exact, 0.01, 0.1)

    @pytest.mark.parametrize("num_rounds", [0, -1])
    def test_invalid_num_rounds(self, num_rounds: int):
        with pytest.raises(ValueError, match="greater than 0"):
            KitaevQPE(num_rounds=num_rounds, num_shots=1)

    @pytest.mark.parametrize("num_shots", [0, -1])
    def test_invalid_num_shots(self, num_shots: int):
        with pytest.raises(ValueError, match="greater than 0"):
            KitaevQPE(num_rounds=1, num_shots=num_shots)


class TestNaiveQPE:
    """Test NaiveQPE class."""

    def test_properties(self):
        qpe = NaiveQPE(num_shots=5, num_bases=2)
        assert qpe.num_ancillas == 1
        assert qpe.powers == (1,)

    @pytest.mark.parametrize(
        "simulation",
        ["trotter", "qdrift", "qubitisation_exact"],
        indirect=True,
    )
    def test_from_error(self, simulation: algorithms.SimulationAlgorithm):
        by_error = [NaiveQPE.from_error(simulation, e, 0.1) for e in ERRORS]
        by_error_shots = [qpe.num_shots for qpe in by_error]
        assert all(a < b for a, b in pairwise(by_error_shots))

        by_prob = [NaiveQPE.from_error(simulation, 0.1, p) for p in FAILURE_PROBS]
        by_prob_shots = [qpe.num_shots for qpe in by_prob]
        assert all(a < b for a, b in pairwise(by_prob_shots))

    @pytest.mark.parametrize("num_shots", [0, -1])
    def test_invalid_num_shots(self, num_shots: int):
        with pytest.raises(ValueError, match="greater than 0"):
            NaiveQPE(num_shots=num_shots, num_bases=1)

    @pytest.mark.parametrize("num_bases", [0, 3])
    def test_invalid_num_bases(self, num_bases: int):
        with pytest.raises(ValueError, match="should be 1 or 2"):
            NaiveQPE(num_shots=1, num_bases=num_bases)  # ty: ignore[invalid-argument-type]


class TestTextbookQPE:
    """Test TextbookQPE class."""

    @pytest.mark.parametrize("num_bits", [1, 3, 6])
    def test_properties(self, num_bits: int):
        qpe = TextbookQPE(num_bits)
        assert qpe.num_ancillas == num_bits
        assert qpe.powers == tuple(2**j for j in range(num_bits))

    @pytest.mark.parametrize(
        "simulation", ["trotter", "qubitisation_exact"], indirect=True
    )
    def test_from_error(self, simulation: algorithms.SimulationAlgorithm):
        by_error = [TextbookQPE.from_error(simulation, e, 0.1) for e in ERRORS]
        by_error_bits = [qpe.num_bits for qpe in by_error]
        assert all(a < b for a, b in pairwise(by_error_bits))

        by_prob = [TextbookQPE.from_error(simulation, 0.1, p) for p in FAILURE_PROBS]
        by_prob_bits = [qpe.num_bits for qpe in by_prob]
        assert all(a < b for a, b in pairwise(by_prob_bits))

    @pytest.mark.parametrize(
        ("hamiltonian_error", "failure_prob", "error_msg"),
        [
            (0.0, 0.1, "greater than 0"),
            (0.1, 0.0, "greater than 0"),
            (0.1, 1.0, "less than 1"),
        ],
    )
    def test_from_error_invalid(
        self,
        trotter: algorithms.Trotter,
        hamiltonian_error: float,
        failure_prob: float,
        error_msg: str,
    ):
        with pytest.raises(ValueError, match=error_msg):
            TextbookQPE.from_error(trotter, hamiltonian_error, failure_prob)

    @pytest.mark.parametrize("num_bits", [0, -2])
    def test_invalid_num_bits(self, num_bits: int):
        with pytest.raises(ValueError, match="greater than 0"):
            TextbookQPE(num_bits)
