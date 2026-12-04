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

"""Tests for logical resource calculations."""

import pytest
from qualtran.resource_counting import GateCounts

from quiche.resources import logical_rotations_to_tgates


class TestLogicalRotationsToTGates:
    """Test logical_rotations_to_tgates function."""

    @pytest.mark.parametrize(
        ("num_rotations", "total_error", "expected_t"),
        [
            (1, 2**-3, 9),
            (4, 2**-2, 4 * 12),
            (1, 0.1, 10),
        ],
    )
    def test_t_count(self, num_rotations: int, total_error: float, expected_t: int):
        gates = GateCounts(rotation=num_rotations)
        actual = logical_rotations_to_tgates(gates, total_error, "direct")
        assert actual == GateCounts(t=expected_t)

    def test_t_count_non_negative(self):
        gates = GateCounts(rotation=2)
        actual = logical_rotations_to_tgates(gates, 4.0, "direct")
        assert actual == GateCounts()

    def test_preserves_other_counts(self):
        gates = GateCounts(t=5, toffoli=2, clifford=7, rotation=1)
        actual = logical_rotations_to_tgates(gates, 2**-3, "direct")
        assert actual == GateCounts(t=5 + 9, toffoli=2, clifford=7)

    def test_no_rotations(self):
        gates = GateCounts(t=3, clifford=1)
        assert logical_rotations_to_tgates(gates, 0.1, "direct") == gates

    @pytest.mark.parametrize("total_error", [0.0, -1.0])
    def test_invalid_total_error(self, total_error: float):
        gates = GateCounts(rotation=1)
        with pytest.raises(ValueError, match="must be positive"):
            logical_rotations_to_tgates(gates, total_error, "direct")

    def test_invalid_rotation_synthesis(self):
        gates = GateCounts(rotation=1)
        with pytest.raises(ValueError, match="not recognised"):
            logical_rotations_to_tgates(gates, 0.1, "other")  # ty: ignore[invalid-argument-type]
