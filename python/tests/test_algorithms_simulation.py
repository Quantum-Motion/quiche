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

"""Tests for Hamiltonian simulation algorithms."""

from math import cos, pi

import pytest

from quiche.algorithms.block_encoding_prep import (
    AliasSampling,
    BlockEncodingPrep,
    ExactRotationTree,
    QROMRotationTree,
)
from quiche.algorithms.simulation import QDRIFT, Qubitisation, Trotter
from quiche.core import PauliSum, PauliWord


class TestQDRIFT:
    """Test QDRIFT class."""

    def test_properties(self, h2: PauliSum):
        qdrift = QDRIFT(h2, time=1.0, num_samples=50, seed=7)
        assert qdrift.num_ancillas == 0
        assert qdrift.num_measurement_bases == 2

    @pytest.mark.parametrize("time", [0.0, -1.0])
    def test_invalid_time(self, h2: PauliSum, time: float):
        with pytest.raises(ValueError, match="greater than 0"):
            QDRIFT(h2, time=time, num_samples=1, seed=1)

    @pytest.mark.parametrize("num_samples", [0, -1])
    def test_invalid_num_samples(self, h2: PauliSum, num_samples: int):
        with pytest.raises(ValueError, match="greater than 0"):
            QDRIFT(h2, time=1.0, num_samples=num_samples, seed=1)

    @pytest.mark.parametrize("seed", [0, -3])
    def test_invalid_seed(self, h2: PauliSum, seed: int):
        with pytest.raises(ValueError, match="greater than 0"):
            QDRIFT(h2, time=1.0, num_samples=1, seed=seed)

    @pytest.mark.parametrize("phase", [-0.5, -0.2, 0.0, 0.25])
    def test_phase_to_energy(self, h2: PauliSum, phase: float):
        qdrift = QDRIFT(h2, time=0.3, num_samples=10, seed=1)
        assert qdrift.phase_to_energy(phase) == pytest.approx(phase * 2 * pi / 0.3)


class TestQubitisation:
    """Test Qubitisation class."""

    @pytest.mark.parametrize(
        ("num_words", "identity", "expected"),
        [
            (1, 0.0, 1),
            (1, 0.5, 1),
            (2, 0.5, 2),
            (4, 0.0, 2),
            (4, 0.5, 3),
        ],
    )
    def test_num_index_ancillas(self, num_words: int, identity: float, expected: int):
        coeffs = (1.0,) * num_words
        words = tuple(PauliWord.from_sparse_string(f"Z({i})") for i in range(num_words))
        ham = PauliSum(coefficients=coeffs, words=words, identity_coefficient=identity)

        qubitisation = Qubitisation(ham, ExactRotationTree())
        assert qubitisation.num_index_ancillas == expected

    @pytest.mark.parametrize(
        ("prep", "num_prep"),
        [
            (ExactRotationTree(), 0),
            (QROMRotationTree(angle_bits=5), 5),
            (AliasSampling(keep_bits=3), 2 * 3 + 4 + 1),
        ],
        ids=["exact", "qrom", "alias"],
    )
    def test_num_ancillas(self, h2: PauliSum, prep: BlockEncodingPrep, num_prep: int):
        qubitisation = Qubitisation(h2, prep)
        assert qubitisation.num_index_ancillas == 4
        assert qubitisation.num_prep_ancillas == num_prep
        assert qubitisation.num_ancillas == 4 + num_prep
        assert qubitisation.num_measurement_bases == 1

    @pytest.mark.parametrize(
        ("phase", "factor"),
        [
            (0.0, 1.0),
            (0.25, 0.0),
            (0.5, -1.0),
            (-0.25, 0.0),
            (0.1, cos(0.2 * pi)),
            (-0.1, cos(0.2 * pi)),
        ],
    )
    def test_phase_to_energy(self, h2: PauliSum, phase: float, factor: float):
        qubitisation = Qubitisation(h2, ExactRotationTree())
        assert qubitisation.phase_to_energy(phase) == pytest.approx(factor * h2.lam)

    def test_invalid_prep(self, h2: PauliSum):
        with pytest.raises(
            ValueError,
            match="should be a dictionary or an instance of",
        ):
            Qubitisation(h2, prep="invalid")  # ty: ignore[invalid-argument-type]


class TestTrotter:
    """Test Trotter class."""

    def test_properties(self, h2: PauliSum):
        trotter = Trotter(h2, time=1.0, order=2, num_steps=10)
        assert trotter.num_ancillas == 0
        assert trotter.num_measurement_bases == 2

    @pytest.mark.parametrize("time", [0.0, -1.0])
    def test_invalid_time(self, h2: PauliSum, time: float):
        with pytest.raises(ValueError, match="greater than 0"):
            Trotter(h2, time=time, order=2, num_steps=1)

    @pytest.mark.parametrize(
        ("order", "error_msg"),
        [
            (0, "greater than 0"),
            (3, "must be 1 or even"),
            (5, "must be 1 or even"),
        ],
    )
    def test_invalid_order(self, h2: PauliSum, order: int, error_msg: str):
        with pytest.raises(ValueError, match=error_msg):
            Trotter(h2, time=1.0, order=order, num_steps=1)

    @pytest.mark.parametrize("num_steps", [0, -1])
    def test_invalid_num_steps(self, h2: PauliSum, num_steps: int):
        with pytest.raises(ValueError, match="greater than 0"):
            Trotter(h2, time=1.0, order=2, num_steps=num_steps)

    @pytest.mark.parametrize("phase", [-0.5, -0.1, 0.0, 0.25])
    def test_phase_to_energy(self, h2: PauliSum, phase: float):
        trotter = Trotter(h2, time=0.3, order=2, num_steps=10)
        assert trotter.phase_to_energy(phase) == pytest.approx(phase * 2 * pi / 0.3)
