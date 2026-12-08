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

"""Helpers for Qualtran bloq tests."""

from collections.abc import Sequence

import qualtran.testing
from qualtran import Bloq
from qualtran.resource_counting import GeneralizerT, QubitCount, get_cost_value


def assert_equivalent_bloq_counts(
    bloq: Bloq,
    generalizer: GeneralizerT | Sequence[GeneralizerT] = lambda bloq: bloq,
) -> None:
    """Assert a bloq's call graph matches the bloq counts of its decomposition."""
    qualtran.testing.assert_equivalent_bloq_counts(bloq=bloq, generalizer=generalizer)


def assert_equivalent_qubit_counts(
    bloq: Bloq,
    generalizer: GeneralizerT | Sequence[GeneralizerT] = lambda bloq: bloq,
) -> None:
    """Assert a bloq's qubit count matches the qubit count of its decomposition."""
    manual = get_cost_value(bloq, QubitCount(), generalizer=generalizer)
    decomp = get_cost_value(
        bloq.decompose_bloq(),
        QubitCount(),
        generalizer=generalizer,
    )
    assert manual == decomp, (
        f"{bloq}: manual qubit count ({manual}) != decomposition qubit count ({decomp})"
    )
