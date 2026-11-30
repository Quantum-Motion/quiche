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

import pytest

from quiche.algorithms.estimation import IterativeQPE, KitaevQPE, NaiveQPE, TextbookQPE


class TestIterativeQPE:
    """Test IterativeQPE class."""

    @pytest.mark.parametrize("num_rounds", [1, 4])
    def test_properties(self, num_rounds: int):
        qpe = IterativeQPE(num_rounds)
        assert qpe.num_ancillas == 1
        assert qpe.powers == tuple(2**j for j in range(num_rounds))

    @pytest.mark.parametrize("num_rounds", [0, -2])
    def test_invalid_num_rounds(self, num_rounds: int):
        with pytest.raises(ValueError, match="greater than 0"):
            IterativeQPE(num_rounds)


class TestKitaevQPE:
    """Test KitaevQPE class."""

    def test_properties(self):
        qpe = KitaevQPE(num_rounds=3, num_shots=10, num_bases=2)
        assert qpe.num_ancillas == 1
        assert qpe.powers == (1, 2, 4)

    @pytest.mark.parametrize("num_rounds", [0, -1])
    def test_invalid_num_rounds(self, num_rounds: int):
        with pytest.raises(ValueError, match="greater than 0"):
            KitaevQPE(num_rounds=num_rounds, num_shots=1, num_bases=1)

    @pytest.mark.parametrize("num_shots", [0, -1])
    def test_invalid_num_shots(self, num_shots: int):
        with pytest.raises(ValueError, match="greater than 0"):
            KitaevQPE(num_rounds=1, num_shots=num_shots, num_bases=1)

    @pytest.mark.parametrize("num_bases", [0, 3])
    def test_invalid_num_bases(self, num_bases: int):
        with pytest.raises(ValueError, match="should be 1 or 2"):
            KitaevQPE(num_rounds=1, num_shots=1, num_bases=num_bases)  # ty: ignore[invalid-argument-type]


class TestNaiveQPE:
    """Test NaiveQPE class."""

    def test_properties(self):
        qpe = NaiveQPE(num_shots=5, num_bases=2)
        assert qpe.num_ancillas == 1
        assert qpe.powers == (1,)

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

    @pytest.mark.parametrize("num_bits", [0, -2])
    def test_invalid_num_bits(self, num_bits: int):
        with pytest.raises(ValueError, match="greater than 0"):
            TextbookQPE(num_bits)
