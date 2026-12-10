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

"""Tests for block encoding PREP algorithms."""

from itertools import pairwise

import pytest

from quiche.algorithms.block_encoding_prep import (
    AliasSampling,
    ExactRotationTree,
    QROMRotationTree,
)
from quiche.core import PauliSum

ERRORS = (1.0, 1e-1, 1e-2, 1e-3)


class TestAliasSampling:
    """Test AliasSampling class."""

    @pytest.mark.parametrize(
        ("keep_bits", "num_index_qubits", "num_ancillas"),
        [(1, 1, 4), (3, 4, 11), (5, 2, 13)],
    )
    def test_properties(self, keep_bits: int, num_index_qubits: int, num_ancillas: int):
        prep = AliasSampling(keep_bits=keep_bits)
        assert prep.num_ancillas(num_index_qubits) == num_ancillas

    @pytest.mark.parametrize("keep_bits", [0, -1])
    def test_invalid_keep_bits(self, keep_bits: int):
        with pytest.raises(ValueError, match="greater than 0"):
            AliasSampling(keep_bits=keep_bits)

    def test_from_error(self, h2: PauliSum):
        keep_bits = [AliasSampling.from_error(h2, e).keep_bits for e in ERRORS]
        assert all(a < b for a, b in pairwise(keep_bits))

    @pytest.mark.parametrize("hamiltonian_error", [0.0, -1.0])
    def test_from_error_invalid_error(self, h2: PauliSum, hamiltonian_error: float):
        with pytest.raises(ValueError, match="greater than 0"):
            AliasSampling.from_error(h2, hamiltonian_error)


class TestExactRotationTree:
    """Test ExactRotationTree class."""

    @pytest.mark.parametrize("num_index_qubits", [1, 4])
    def test_properties(self, num_index_qubits: int):
        assert ExactRotationTree().num_ancillas(num_index_qubits) == 0

    def test_from_error(self, h2: PauliSum):
        assert ExactRotationTree.from_error(h2, 0.1) == ExactRotationTree()


class TestQROMRotationTree:
    """Test QROMRotationTree class."""

    @pytest.mark.parametrize("angle_bits", [1, 5])
    @pytest.mark.parametrize("num_index_qubits", [1, 4])
    def test_properties(self, angle_bits: int, num_index_qubits: int):
        prep = QROMRotationTree(angle_bits=angle_bits)
        assert prep.num_ancillas(num_index_qubits) == angle_bits

    @pytest.mark.parametrize("angle_bits", [0, -1])
    def test_invalid_angle_bits(self, angle_bits: int):
        with pytest.raises(ValueError, match="greater than 0"):
            QROMRotationTree(angle_bits=angle_bits)

    def test_from_error(self, h2: PauliSum):
        angle_bits = [QROMRotationTree.from_error(h2, e).angle_bits for e in ERRORS]
        assert all(a < b for a, b in pairwise(angle_bits))

    @pytest.mark.parametrize("hamiltonian_error", [0.0, -1.0])
    def test_from_error_invalid_error(self, h2: PauliSum, hamiltonian_error: float):
        with pytest.raises(ValueError, match="greater than 0"):
            QROMRotationTree.from_error(h2, hamiltonian_error)
