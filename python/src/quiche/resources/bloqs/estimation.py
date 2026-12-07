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

"""Quantum phase estimation routines."""

import abc
import numbers
from collections.abc import Callable
from typing import Literal

import attrs
import numpy as np
import sympy
from qualtran import (
    Bloq,
    BloqBuilder,
    CBit,
    CtrlSpec,
    QAny,
    QUInt,
    Register,
    Side,
    Signature,
    SoquetT,
)
from qualtran.bloqs.basic_gates import Hadamard, MeasureZ, Power, Rz, SGate
from qualtran.bloqs.bookkeeping import Allocate, Partition, Split
from qualtran.bloqs.phase_estimation import RectangularWindowState
from qualtran.bloqs.qft import QFTTextBook
from qualtran.bloqs.qubitization.qubitization_walk_operator import (
    QubitizationWalkOperator,
)
from qualtran.resource_counting import (
    BloqCountDictT,
    CostKey,
    QubitCount,
    SympySymbolAllocator,
    get_cost_value,
)

from .simulation import QDRIFT, Trotterisation


@attrs.frozen
class _SingleAncillaQPE(Bloq):
    """
    Base class for single-ancilla QPE algorithms.

    Provides the common Hadamard-test structure used for Naive QPE, Kitaev QPE and
    Iterative QPE.

    ::

        |0>   ---H---[S†]------•------[Rz]---H---- meas
                               |
        |psi> -------------U^exponent-------------

    ``S†`` applied if measuring imaginary component.
    ``Rz`` used for feedback rotation in Iterative QPE (enabled according to the
    ``apply_feedback`` property).

    The exponent of the propagator is also determined by the ``exponent`` property.

    Parameters
    ----------
    simulation : Bloq
        Bloq implementing the Hamiltonian simulation.
    mode : {'re', 'im'}
        Specifies whether to measure the real or imaginary part of the expectation
        value.

    Registers
    ---------
    system : QAny
        Qubits used for Hamiltonian simulation.
    estimation_bit : CBit, RIGHT
        Measurement result of the phase estimation ancilla.

    Raises
    ------
    ValueError
        If ``exponent`` is not a positive integer, or if ``mode`` is not ``'re'`` or
        ``'im'``.
    """

    simulation: Bloq
    mode: Literal["re", "im"]

    def __attrs_post_init__(self) -> None:
        """Input validator."""
        if not isinstance(self.exponent, numbers.Integral) or self.exponent < 1:
            error_msg = "Exponent must be positive integer."
            raise ValueError(error_msg)
        if self.mode not in ("re", "im"):
            error_msg = "Measurement mode must be either 're' or 'im'."
            raise ValueError(error_msg)

    @property
    @abc.abstractmethod
    def exponent(self) -> int:
        """Power to which the propagator is raised."""
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def apply_feedback(self) -> bool:
        """Whether a feedback rotation precedes the final Hadamard or not."""
        raise NotImplementedError

    @property
    def controlled_propagator(self) -> Bloq:
        """The controlled propagator ``C[U^exponent]``."""
        return (
            self.simulation.controlled()
            if self.exponent == 1
            else Power(self.simulation.controlled(), self.exponent)
        )

    @property
    def num_simulation_qubits(self) -> int:
        """Number of qubits used for Hamiltonian simulation."""
        return self.simulation.signature.get_left("system").total_bits()

    @property
    def num_estimation_bits(self) -> int:
        """Number of estimation qubits."""
        return 1

    @property
    def signature(self) -> Signature:
        """Define input and/or output registers of the bloq."""
        return Signature(
            [
                Register("system", dtype=QAny(self.num_simulation_qubits)),
                Register("estimation_bit", dtype=CBit(), side=Side.RIGHT),
            ]
        )

    def my_static_costs(self, cost_key: CostKey) -> int:
        """Return qubit counts (not including any rotation-synthesis ancillas)."""
        if isinstance(cost_key, QubitCount) and (
            isinstance(self.simulation, (QDRIFT, Trotterisation))
        ):
            return self.num_simulation_qubits + 1
        return NotImplemented

    def build_composite_bloq(
        self,
        bb: BloqBuilder,
        **soqs: SoquetT,
    ) -> dict[str, SoquetT]:
        """Implement bloq decomposition into sub-bloqs."""
        system = soqs["system"]

        estimation = bb.add(RectangularWindowState(self.num_estimation_bits))

        if self.mode == "im":
            estimation = bb.add(SGate(is_adjoint=True), q=estimation)

        estimation, system = bb.add(
            self.controlled_propagator,
            ctrl=estimation,
            system=system,
        )

        if self.apply_feedback:
            theta = sympy.Symbol("a")
            estimation = bb.add(Rz(theta), q=estimation)

        estimation = bb.add(Hadamard(), q=estimation)
        estimation_bit = bb.add(MeasureZ(), q=estimation)

        return {"system": system, "estimation_bit": estimation_bit}

    def build_call_graph(self, ssa: SympySymbolAllocator) -> BloqCountDictT:  # noqa: ARG002
        """Build call graph for single-ancilla QPE."""
        bloq_counts = {
            RectangularWindowState(self.num_estimation_bits): 1,
            self.controlled_propagator: 1,
            Hadamard(): 1,
            MeasureZ(): 1,
        }

        if self.mode == "im":
            bloq_counts[SGate(is_adjoint=True)] = 1

        if self.apply_feedback:
            theta = sympy.Symbol("a")
            bloq_counts[Rz(theta)] = 1

        return bloq_counts


@attrs.frozen
class NaiveQPE(_SingleAncillaQPE):
    """
    Naive, single-ancilla phase estimation (Hadamard test).

    Uses a controlled application of the propagator U to estimate its expectation value
    in a provided initial state. Only one ancilla is used during the Hadamard test.

    If the measurement mode is "re", the bloq represents the following circuit

    ::

        |0>   ------H------•--------H----- meas
                           |
        |psi> -------------U--------------

    and if it is "im", the bloq represents the following circuit

    ::

        |0>   ---H---S†----•------- H ---- meas
                           |
        |psi> -------------U--------------

    Parameters
    ----------
    simulation : Bloq
        Bloq implementing the Hamiltonian simulation.
    mode : {'re', 'im'}
        Specifies whether to measure the real or imaginary part of the expectation
        value.

    Registers
    ---------
    system : QAny
        Qubits used for Hamiltonian simulation.
    estimation_bit : CBit, RIGHT
        Measurement result of the phase estimation ancilla.

    Raises
    ------
    ValueError
        If ``mode`` is not ``'re'`` or ``'im'``.
    """

    simulation: Bloq
    mode: Literal["re", "im"]

    @property
    def exponent(self) -> int:
        """Power to which the propagator is raised (always 1 for Naive QPE)."""
        return 1

    @property
    def apply_feedback(self) -> bool:
        """Whether a feedback rotation is applied (``False`` for Naive QPE)."""
        return False


@attrs.frozen
class KitaevQPE(_SingleAncillaQPE):
    r"""
    Kitaev single-ancilla phase estimation.

    For a unitary operator :math:`U` and an initial state that approximates some
    eigenstate :math:`|\psi\rangle`, estimate the phase theta in :math:`U|\psi\rangle =
    e^{2 \pi i \theta} |\psi\rangle`. The Kitaev QPE estimates the :math:`k`-th digit of
    the phase by applying the propagator :math:`U^{2^k}` for increasing :math:`k`
    values.
    This bloq implements the QPE for a single selection of :math:`k`. It needs to be
    called multiple times with different :math:`k` values to reflect a full phase
    estimation.

    If the measurement mode is "re", the bloq represents the following circuit

    ::

        |0>   ------H------•--------H----- meas
                           |
        |psi> -------------U^(2^k)--------

    and if it is "im", the bloq represents the following circuit

    ::

        |0>   ---H---S†----•------- H ---- meas
                           |
        |psi> -------------U^(2^k)--------

    Parameters
    ----------
    simulation : Bloq
        Bloq implementing the Hamiltonian simulation.
    k : int
        Controls the exponent of the propagator U as described above.
    mode : {'re', 'im'}
        Specifies whether to measure the real or imaginary part of the expectation
        value.

    Registers
    ---------
    system : QAny
        Qubits used for Hamiltonian simulation.
    estimation_bit : CBit, RIGHT
        Measurement result of the phase estimation ancilla.

    Raises
    ------
    ValueError
        If ``k`` is negative, or if ``mode`` is not ``'re'`` or ``'im'``.
    """

    simulation: Bloq
    k: int
    mode: Literal["re", "im"]

    @property
    def exponent(self) -> int:
        """Power to which the propagator is raised (:math:`2^k` for Kitaev QPE)."""
        return 2**self.k

    @property
    def apply_feedback(self) -> bool:
        """Whether a feedback rotation is applied (``False`` for Kitaev QPE)."""
        return False


@attrs.frozen
class IterativeQPE(_SingleAncillaQPE):
    r"""
    Iterative phase estimation.

    For a unitary operator :math:`U` and an initial state that approximates some
    eigenstate :math:`|\psi\rangle`, estimate the phase theta in :math:`U|\psi\rangle =
    e^{2 \pi i \theta} |\psi\rangle`.

    In iterative QPE, a rotation around :math:`Z` is inserted between the controlled
    propagator and the second Hadamard gate. The rotation angle depends on previous
    measurements, which we cannot evaluate in Qualtran. Instead we use symbolic angles.

    This bloq implements the QPE for a single selection of :math:`k`. It needs to be
    called multiple times with different :math:`k` values to reflect a full phase
    estimation.

    If the measurement mode is "re", the bloq represents the following circuit

    ::

        |0>   ------H------•----Rz----H----- meas
                           |
        |psi> -------------U^(2^k)----------

    and if it is "im", the bloq represents the following circuit

    ::

        |0>   ---H---S†----•----Rz---H---- meas
                           |
        |psi> -------------U^(2^k)----------

    Parameters
    ----------
    simulation : Bloq
        Bloq implementing the Hamiltonian simulation.
    k : int
        Controls the exponent of the propagator U as described above.
    mode : {'re', 'im'}
        Specifies whether to measure the real or imaginary part of the expectation
        value.

    Registers
    ---------
    system : QAny
        Qubits used for Hamiltonian simulation.
    estimation_bit : CBit, RIGHT
        Measurement result of the phase estimation ancilla.

    Raises
    ------
    ValueError
        If ``k`` is negative, or if ``mode`` is not ``'re'`` or ``'im'``.
    """

    simulation: Bloq
    k: int
    mode: Literal["re", "im"]

    @property
    def exponent(self) -> int:
        """Power to which the propagator is raised (:math:`2^k` for Iterative QPE)."""
        return 2**self.k

    @property
    def apply_feedback(self) -> bool:
        """Whether a feedback rotation is applied (``True`` for Iterative QPE)."""
        return True


# TODO(Vasco): refactor bloqs below.


@attrs.frozen
class TextbookQPE(Bloq):
    """
    End-to-end QPE routine including state preparation, simulation and QFT.

    Parameters
    ----------
    simulation_factory : Callable[[int], Bloq]
        Factory returning the ladder bloq (``TrotterLadder`` or ``QubitisationLadder``)
        for a given QPE ancilla.
    num_data : int
        Number of qubits used to represent the target system.
    num_qpe_ancillas : int
        Number of qubits used to represent the phase for phase estimation.
    num_other_ancillas : int
        Number of additional ancillas (e.g. for block encoding), allocated within the
        bloq and returned via the ``other_ancillas`` register.

    Registers
    ---------
    data : QAny
        Qubits representing the target system.
    other_ancillas : QAny, RIGHT
        Additional ancillas entangled with the system. Only present if
        ``num_other_ancillas > 0``.
    estimation_bits : CBit, RIGHT
        Measurement results of the phase estimation ancillas, with shape
        ``(num_qpe_ancillas,)``, most significant bit first (big-endian).
    """

    simulation_factory: Callable[[int], Bloq]

    num_data: int
    num_qpe_ancillas: int
    num_other_ancillas: int

    def my_static_costs(self, cost_key: CostKey) -> int:
        """Return qubit counts (not including any rotation-synthesis ancillas)."""
        # There are three stages to the QPE:
        # 1. State preparation on simulation and estimation registers
        #    The static cost currently assumes that there are no ancilla
        #    used for this part.
        # 2. Controlled time propagation
        #    If the propagation is done with Trotter methods, then there are no ancilla
        #    due to the time evolution, and the width of this part is equal to the
        #    number of data qubits plus number of estimation qubits.
        # 3. Inverse QFT on estimation register
        #    The QFT needs one ancilla qubit for the PhaseGradientUnitary. Note that
        #    this is independent of the number of estimation qubits: There is a number
        #    of ancilla allocated, but they are all allocated sequentially and thus only
        #    contribute one ancilla.
        # FullQPE is only really used with Trotter methods, so there is no accounting
        # for qubitisation in here.
        #
        # First, generate a factory instance in order to determine which type of QPE
        # we are doing.
        factory_instance = self.simulation_factory(0)
        if isinstance(cost_key, QubitCount):
            if isinstance(factory_instance, TrotterLadder):
                # As described above, the number of qubits is equal to the number of
                # simulation plus estimation qubits, plus the ancilla needed for the
                # inverse QFT.
                return (
                    self.num_data + self.num_other_ancillas + self.num_qpe_ancillas + 1
                )
            if isinstance(factory_instance, QubitisationLadder):
                # The Trotter and qubitisation approaches only differ in step 2.
                # In qubitisation:
                # First, a walk operator is applied on the data + ancilla qubits, being
                # controlled from one of the estimation ancilla. Subsequently, each
                # time propagation involves a reflection operator controlled by one of
                # the estimation ancilla, followed by an (uncontrolled) walk operator,
                # followed by an adjoint reflection controlled by an estimation ancilla.
                # The qubit count only cares about the widest part of the algorithm.
                # This can be found by finding the width of the controlled reflection
                # and the width of the controlled walk.
                num_reflect = get_cost_value(
                    self.simulation_factory(0).walk.reflect.controlled(
                        ctrl_spec=CtrlSpec(cvs=(0,))
                    ),
                    QubitCount(),
                )
                num_walk = get_cost_value(
                    self.simulation_factory(0).walk.controlled(), QubitCount()
                )
                # Calculate the ancillas allocated and deallocated on the fly by
                # subtracting the qubits that are kept throughout the algorithm.
                tmp_ancillas_reflect = num_reflect - self.num_other_ancillas - 1
                tmp_ancillas_walk = (
                    num_walk - self.num_other_ancillas - self.num_data - 1
                )
                tmp_ancillas_qft = 1
                # get the temporary ancillas for the QubitisationLadder
                tmp_ancillas_prop = max(tmp_ancillas_reflect, tmp_ancillas_walk)
                # get overall temporary ancillas
                tmp_ancillas = max(tmp_ancillas_prop, tmp_ancillas_qft)
                # The width of the QPE up to the QFT is then the number of temporary
                # ancillas plus the permanent ancillas plus the data qubits.
                return (
                    self.num_qpe_ancillas
                    + self.num_other_ancillas
                    + self.num_data
                    + tmp_ancillas
                )

        return NotImplemented

    @property
    def signature(self) -> Signature:
        """Define input and/or output registers of the bloq."""
        registers = [Register("data", QAny(self.num_data))]

        if self.num_other_ancillas > 0:
            registers.append(
                Register(
                    "other_ancillas", QAny(self.num_other_ancillas), side=Side.RIGHT
                )
            )

        registers.append(
            Register(
                "estimation_bits",
                CBit(),
                shape=(self.num_qpe_ancillas,),
                side=Side.RIGHT,
            )
        )

        return Signature(registers)

    def build_composite_bloq(
        self,
        bb: BloqBuilder,
        **soqs: SoquetT,
    ) -> dict[str, SoquetT]:
        """Implement bloq decomposition into sub-bloqs."""
        data = soqs["data"]

        # Hadamard on ancillas
        qpe_ancillas = bb.add(RectangularWindowState(self.num_qpe_ancillas))

        if self.num_other_ancillas > 0:
            other_ancillas = bb.allocate(self.num_other_ancillas)

            # Generic unitary ladder constructor
            for i in range(self.num_qpe_ancillas):
                data, qpe_ancillas, other_ancillas = bb.add(
                    self.simulation_factory(i),
                    data=data,
                    qpe_ancillas=qpe_ancillas,
                    other_ancillas=other_ancillas,
                )

        else:
            for i in range(self.num_qpe_ancillas):
                data, qpe_ancillas = bb.add(
                    self.simulation_factory(i),
                    data=data,
                    qpe_ancillas=qpe_ancillas,
                )

        # Inverse QFT
        iqft = QFTTextBook(self.num_qpe_ancillas).adjoint()
        qpe_ancillas = bb.add(iqft, q=qpe_ancillas)
        estimation_bits = np.array(
            [bb.add(MeasureZ(), q=q) for q in bb.split(qpe_ancillas)]
        )

        out_soqs = {"data": data, "estimation_bits": estimation_bits}
        if self.num_other_ancillas > 0:
            out_soqs["other_ancillas"] = other_ancillas
        return out_soqs

    def build_call_graph(self, ssa: SympySymbolAllocator) -> BloqCountDictT:  # noqa: ARG002
        """Build call graph for TextbookQPE."""
        bloq_counts = {RectangularWindowState(self.num_qpe_ancillas): 1}

        for i in range(self.num_qpe_ancillas):
            bloq_counts[self.simulation_factory(index=i)] = 1

        bloq_counts[QFTTextBook(self.num_qpe_ancillas).adjoint()] = 1

        # Bookkeeping terms.
        if self.num_other_ancillas > 0:
            bloq_counts[Allocate(QAny(self.num_other_ancillas))] = 1

        # QUInt type since last producer (QFTTextBook) outputs QUInt
        bloq_counts[Split(QUInt(self.num_qpe_ancillas))] = 1
        bloq_counts[MeasureZ()] = self.num_qpe_ancillas

        return bloq_counts


@attrs.frozen
class TrotterLadder(Bloq):
    """
    Routine to construct controlled Trotter evolution operator as needed for QPE.

    Applies :math:`U^{2^k}`, controlled on QPE ancilla :math:`k`, where :math:`U` is the
    simulation bloq.

    Parameters
    ----------
    index : int
        Index, :math:`k`, of the controlling QPE ancilla.
    simulation : Trotterisation | QDRIFT
        Bloq implementing the Hamiltonian simulation.
    num_data : int
        Number of qubits used to represent the target system.
    num_qpe_ancillas : int
        Number of qubits used to represent the phase for phase estimation.

    Registers
    ---------
    data : QAny
        Qubits representing the target system.
    qpe_ancillas : QAny
        Qubits representing the phase accumulated during phase estimation.
    """

    # Index must be first parameter
    index: int
    simulation: Trotterisation | QDRIFT

    num_data: int
    num_qpe_ancillas: int

    def my_static_costs(self, cost_key: CostKey) -> int:
        """Return qubit counts (not including any rotation-synthesis ancillas)."""
        if isinstance(cost_key, QubitCount) and (
            isinstance(self.simulation, (Trotterisation, QDRIFT))
        ):
            return self.num_data + self.num_qpe_ancillas
        return NotImplemented

    @property
    def signature(self) -> Signature:
        """Define input and/or output registers of the bloq."""
        return Signature.build(data=self.num_data, qpe_ancillas=self.num_qpe_ancillas)

    def build_composite_bloq(
        self, bb: BloqBuilder, **soqs: SoquetT
    ) -> dict[str, SoquetT]:
        """Implement bloq decomposition into sub-bloqs."""
        data = soqs["data"]
        qpe_ancillas = soqs["qpe_ancillas"]
        ancilla_qubits = bb.split(qpe_ancillas)

        # Generate the controlled simulation bloq and add it to the BloqBuilder. For
        # Trotter methods, the process is the same for each index.
        c_simulation = self.simulation.controlled()
        ancilla_qubits[self.index], data = bb.add(
            Power(c_simulation, 2**self.index),
            ctrl=ancilla_qubits[self.index],
            system=data,
        )

        qpe_ancillas = bb.join(ancilla_qubits)

        return {"data": data, "qpe_ancillas": qpe_ancillas}

    def build_call_graph(self, ssa: SympySymbolAllocator) -> BloqCountDictT:  # noqa: ARG002
        """Build call graph for TrotterLadder."""
        return {
            Power(self.simulation.controlled(), 2**self.index): 1,
        }


@attrs.frozen
class QubitisationLadder(Bloq):
    """
    Routine to construct controlled Qubitisation operator as needed for QPE.

    Parameters
    ----------
    index : int
        Index, :math:`k`, of the controlling QPE ancilla.
    walk : QubitizationWalkOperator
        Qubitisation walk operator built from the Hamiltonian block encoding.
    num_data : int
        Number of qubits used to represent the target system.
    num_qpe_ancillas : int
        Number of qubits used to represent the phase for phase estimation.
    num_selection_ancillas : int
        Total number of block-encoding ancillas (selection plus phase gradient
        qubits).

    Registers
    ---------
    data : QAny
        Qubits representing the target system.
    qpe_ancillas : QAny
        Qubits representing the phase accumulated during phase estimation.
    other_ancillas : QAny
        Block-encoding ancillas.
    """

    # Index must be first parameter
    index: int
    walk: QubitizationWalkOperator

    num_data: int
    num_qpe_ancillas: int
    num_selection_ancillas: int

    @property
    def signature(self) -> Signature:
        """Define input and/or output registers of the bloq."""
        return Signature.build(
            data=self.num_data,
            qpe_ancillas=self.num_qpe_ancillas,
            other_ancillas=self.num_selection_ancillas,
        )

    # Decomposition derived from qualtran/bloqs/phase_estimation/qubitization_qpe.py
    # Copyright 2024 Google LLC.
    # Licensed under the Apache License 2.0.
    # Modified to `Ladder` Bloq structure with index parameter. Further modified to
    # include signal state preparation and correct the exponent of the walk operator.
    def build_composite_bloq(
        self, bb: BloqBuilder, **soqs: SoquetT
    ) -> dict[str, SoquetT]:
        """Implement bloq decomposition into sub-bloqs."""
        target = soqs["data"]
        qpe_ancillas = soqs["qpe_ancillas"]
        be_ancillas = soqs["other_ancillas"]
        qpe_ancilla_qubits = bb.split(qpe_ancillas)

        be = self.walk.block_encoding
        regs = (
            Register("selection", QAny(be.select.selection_bitsize)),
            Register("phase_gradient", QAny(be.prepare.phase_bitsize)),
        )
        partition = Partition(n=self.num_selection_ancillas, regs=regs)
        selection, phase_gradient = bb.add(partition, x=be_ancillas)

        reflect_controlled = self.walk.reflect.controlled(ctrl_spec=CtrlSpec(cvs=0))
        walk_controlled = self.walk.controlled()

        # Apply the suitable bloq depending on the index. If index is 0, then apply the
        # controlled walk operator. Otherwise, apply controlled reflections and a power
        # of the (uncontrolled) walk operator.
        if self.index == 0:
            # Prepare signal state for block encoding ancillas if needed
            selection = bb.add(
                self.walk.block_encoding.signal_state,
                selection=selection,
            )

            qpe_ancilla_qubits[0], selection, target, phase_gradient = bb.add(
                walk_controlled,
                ctrl=qpe_ancilla_qubits[0],
                selection=selection,
                target=target,
                phase_gradient=phase_gradient,
            )

        else:
            qpe_ancilla_qubits[self.index], selection = bb.add(
                reflect_controlled,
                control=qpe_ancilla_qubits[self.index],
                selection=selection,
            )

            selection, target, phase_gradient = bb.add(
                Power(self.walk, 2 ** (self.index - 1)),
                selection=selection,
                target=target,
                phase_gradient=phase_gradient,
            )

            qpe_ancilla_qubits[self.index], selection = bb.add(
                reflect_controlled,
                control=qpe_ancilla_qubits[self.index],
                selection=selection,
            )

        be_ancillas = bb.add(
            partition.adjoint(),
            selection=selection,
            phase_gradient=phase_gradient,
        )

        return {
            "data": target,
            "qpe_ancillas": bb.join(qpe_ancilla_qubits),
            "other_ancillas": be_ancillas,
        }

    def build_call_graph(self, ssa: SympySymbolAllocator) -> BloqCountDictT:  # noqa: ARG002
        """Build call graph for QubitisationLadder."""
        reflect_controlled = self.walk.reflect.controlled(ctrl_spec=CtrlSpec(cvs=0))
        walk_controlled = self.walk.controlled()
        signal_state = self.walk.block_encoding.signal_state

        bloq_counts = {}
        if self.index == 0:
            bloq_counts[walk_controlled] = 1
            bloq_counts[signal_state] = 1
        else:
            bloq_counts[Power(self.walk, 2 ** (self.index - 1))] = 1
            bloq_counts[reflect_controlled] = 2
        return bloq_counts
