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

"""Binary word encodings for QROM data loading."""

from collections.abc import Iterable
from operator import index
from typing import NewType, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qualtran.linalg.lcu_util import preprocess_probabilities_for_reversible_sampling

from quiche.core.electronic import DFTHCHamiltonian

OuterData = NewType("OuterData", tuple[tuple[int, int], ...])
"""``(alt, keep)`` pairs for the outer ``QROAMClean``, indexed ``[outer_index]``."""

InnerData = NewType("InnerData", tuple[tuple[int, ...], ...])
"""Packed alias words for ``InnerQROM``, indexed ``[outer_index][inner_index]``."""

InnerSignData = NewType("InnerSignData", tuple[tuple[int, ...], ...])
"""Sign bits of the SF coefficients, indexed ``[outer_index][inner_index]``."""

TailData = NewType("TailData", tuple[tuple[int, int], ...])
"""``(rotations, G_1)`` pairs for ``InnerQROMTail``, indexed ``[outer_index - RC]``."""

RotationData = NewType("RotationData", tuple[tuple[int, ...], ...])
"""Packed rotation words loaded by ``RotationQROM``, indexed ``[rank][inner_index]``."""


def _as_word_table(
    value: Iterable[Iterable[SupportsIndex]],
) -> tuple[tuple[int, ...], ...]:
    """Coerce a nested iterable of integer words to nested tuples of Python integers."""
    return tuple(tuple(index(word) for word in row) for row in value)


def as_outer_data(
    value: Iterable[tuple[SupportsIndex, SupportsIndex]] | None,
) -> OuterData | None:
    """Coerce outer `alt` and `keep` values to tuples of Python integers."""
    if value is None:
        return None
    return OuterData(tuple((index(alt), index(keep)) for alt, keep in value))


def as_inner_data(
    value: Iterable[Iterable[SupportsIndex]] | None,
) -> InnerData | None:
    """Coerce packed alias sampling words to nested tuples of Python integers."""
    if value is None:
        return None
    return InnerData(_as_word_table(value))


def as_inner_sign_data(
    value: Iterable[Iterable[SupportsIndex]] | None,
) -> InnerSignData | None:
    """Coerce sign bits of the SF coefficients to nested tuples of Python integers."""
    if value is None:
        return None
    return InnerSignData(_as_word_table(value))


def as_tail_data(
    value: Iterable[tuple[SupportsIndex, SupportsIndex]] | None,
) -> TailData | None:
    """Coerce tail words and `G_1` bits to tuples of Python integers."""
    if value is None:
        return None
    return TailData(tuple((index(word), index(g_1)) for word, g_1 in value))


def as_rotation_data(
    value: Iterable[Iterable[SupportsIndex]] | None,
) -> RotationData | None:
    """Coerce packed rotation words to nested tuples of Python integers."""
    if value is None:
        return None
    return RotationData(_as_word_table(value))


def givens_angles(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Compute the Givens rotation angles that encode each vector along the last axis.

    Each vector of length :math:`N` is encoded as the :math:`N - 1` angles of a
    ladder of nearest-neighbour Givens rotations ([Low2025]_, appendix 5B). Angle
    :math:`k` is ``arctan2(norm(v[k + 1:]), v[k])``, except that the last angle keeps
    the sign of the final component. The angles are unchanged by positive rescaling,
    so the vectors do not need to be normalised.

    Parameters
    ----------
    vectors : NDArray[np.float64]
        Real array of shape ``(..., N)``. Each vector along the last axis is encoded
        independently.

    Returns
    -------
    NDArray[np.float64]
        An array of rotation (Givens) angles in radians of shape ``(R, B, N-1)``.

    References
    ----------
    .. [Low2025] G. H. Low et al., "Fast Quantum Simulation of Electronic Structure
        by Spectral Amplification", Phys. Rev. X, vol. 15, no. 4, p. 041016,
        Oct. 2025.
    """
    current = vectors[..., :-1]
    next_ = vectors[..., 1:]

    suffix_sum_squares = np.flip(
        np.cumsum(np.flip(next_**2, axis=-1), axis=-1), axis=-1
    )
    suffix_norm = np.sqrt(suffix_sum_squares)

    # The last remainder is the final coordinate itself; it keeps its sign,
    # otherwise flipping it would give the same angles.
    suffix_norm[..., -1:] = next_[..., -1:]

    return np.arctan2(suffix_norm, current)


def outer_qrom_weights(dfthc_hamiltonian: DFTHCHamiltonian) -> NDArray[np.float64]:
    r"""
    Compute the weights of the outer indices that the outer QROAM alias samples.

    The outer state preparation (eq. (B10) of [Low2025]_) gives the outer index
    :math:`x_o` the probability :math:`\omega_{x_o} / (2 \Lambda)`. The weights
    :math:`\omega_{x_o}` are the squared normalisations :math:`\lambda^2` summed in
    eqs. (B6) to (B8).

    1. The SF term :math:`(r, c)`, at :math:`x_o = rC + c < RC`, has the squared
       normalisation of eqs. (32) and (B6):

       .. math::

           \omega_{rC + c} = \lambda_{\mathrm{SF}, rc}^2
           = \frac{1}{2} \left( \sum_{b=0}^{B} |w_b^{(rc)}| \right)^2,

       where :math:`w_B^{(rc)}` is the identity coefficient (below eq. (24)). The
       sum is over a row of ``inner_qrom_coefficients``.

    2. The tail term :math:`j`, at :math:`x_o = RC + j`, has the squared
       normalisations of eqs. (31), (B7) and (B8), summed over both spins:

       .. math::

           \omega_{RC + j} = \sum_{\sigma \in \{0, 1\}} \lambda_{G^\sigma, j}^2
           = 2 |\varepsilon_j|,

       where :math:`G` is :math:`D_1` or :math:`Q_1` and :math:`\varepsilon_j` is
       the :math:`j`-th eigenvalue of :math:`h^{(1)'}` in descending order. 
       The spin is not part of :math:`x_o`, but is set by a separate qubit in
       :math:`|+\rangle` ([Low2025]_, appendix B3).

    The weights add up to :math:`2 \Lambda` (eq. (B9)), with :math:`\Lambda` the
    normalisation of eq. (33). They are all non-negative. :math:`w_b^{(rc)}` are the
    `weight_vectors` and :math:`h^{(1)'}` is the ``sos_one_body`` matrix.

    Parameters
    ----------
    dfthc_hamiltonian : DFTHCHamiltonian
        A QUICHE DFTHCHamiltonian object containing the factors whose weights need
        to be encoded into alias sampling words.

    Returns
    -------
    NDArray[np.float64]
        An array of non-negative weights of shape ``(R * C + N,)``, indexed
        ``[outer_index]``, with the SF terms first.

    References
    ----------
    .. [Low2025] G. H. Low et al., "Fast Quantum Simulation of Electronic Structure
        by Spectral Amplification", Phys. Rev. X, vol. 15, no. 4, p. 041016,
        Oct. 2025.
    """
    # Step 1: row x_o = rC + c of the inner coefficients is SF term (r, c).
    sf_norms = np.abs(inner_qrom_coefficients(dfthc_hamiltonian)).sum(axis=1)
    sf_weights = 0.5 * sf_norms**2

    # Step 2: one weight per eigenvalue, covering both spins.
    eigenvalues, _ = _tail_eigendecomposition(dfthc_hamiltonian)
    tail_weights = 2 * np.abs(eigenvalues)

    # The SF terms come first, then the tail terms at x_o = RC + j (p. 31).
    return np.concatenate([sf_weights, tail_weights])


def inner_qrom_coefficients(dfthc_hamiltonian: DFTHCHamiltonian) -> NDArray[np.float64]:
    r"""
    Compute the signed SF coefficients that ``InnerQROM`` loads.

    Each squared factor of the sum-of-squares representation (eq. (23) of
    [Low2025]_) is a linear combination of :math:`Z` operators on the rotated
    spin-orbitals and the identity, as applied by ``SelectDFTHC``. The coefficients
    are calculated as follows.

    1. Write each number operator as :math:`n_{b\sigma} = (I - Z_{b\sigma})/2`, so
       that the squared factor :math:`(r, c)` becomes

       .. math::

           \alpha_{rc} I + \sum_b w_b^{(rc)} \sum_\sigma n_{b\sigma}
           = w_B^{(rc)} I - \frac{1}{2} \sum_b w_b^{(rc)} \sum_\sigma Z_{b\sigma}.

    2. Collect the identity coefficient (below eq. (24)):

       .. math::

           w_B^{(rc)} = \alpha_{rc} + \sum_b w_b^{(rc)}.

    3. Order the coefficients of each factor as :math:`Z` terms first, then the
       identity term at :math:`b = B`:

       .. math::

           \left(-w_0^{(rc)}, \ldots, -w_{B-1}^{(rc)}, w_B^{(rc)}\right).

    4. Label factor :math:`(r, c)` by the outer index :math:`x_o = rC + c`, giving
       coefficients :math:`c_{x_o, b}` with :math:`x_o \in [0, RC)` and
       :math:`b \in [0, B]`.

    The spin sum and the factor :math:`1/2` are handled by the spin qubit, not the
    alias sampling. Here :math:`w_b^{(rc)}` are the `weight_vectors` and
    :math:`\alpha_{rc}` the `identity_weights`.

    Parameters
    ----------
    dfthc_hamiltonian : DFTHCHamiltonian
        A QUICHE DFTHCHamiltonian object containing the weights that need to be
        encoded into alias sampling words.

    Returns
    -------
    NDArray[np.float64]
        An array of signed coefficients of shape ``(R * C, B + 1)``, indexed
        ``[outer_index][inner_index]``, with the identity term last.

    References
    ----------
    .. [Low2025] G. H. Low et al., "Fast Quantum Simulation of Electronic Structure
        by Spectral Amplification", Phys. Rev. X, vol. 15, no. 4, p. 041016,
        Oct. 2025.
    """
    num_factors = dfthc_hamiltonian.num_ranks * dfthc_hamiltonian.num_copies
    num_inner = dfthc_hamiltonian.num_bases + 1

    # (R, B, C) -> (R, C, B), so that each row of the result is one factor (r, c).
    weights = dfthc_hamiltonian.weight_vectors.transpose(0, 2, 1)

    alphas = dfthc_hamiltonian.identity_weights[:, :, np.newaxis]
    identity = alphas + weights.sum(axis=2, keepdims=True)

    coefficients = np.concatenate([-weights, identity], axis=2)
    return coefficients.reshape(num_factors, num_inner)


def inner_qrom_signs(dfthc_hamiltonian: DFTHCHamiltonian) -> InnerSignData:
    r"""
    Compute the sign bits of the SF coefficients for the phase fixup of the inner QROM.

    The sign bit of entry :math:`i` of factor :math:`x_o` is
    :math:`s_i = [c_{x_o, i} < 0]`, with the coefficients of
    ``inner_qrom_coefficients``. The bits are not loaded into qubits. They are
    classical data for compiling the phase fixup of the measurement-based erasure
    of the inner QROM, which applies :math:`(-1)^{s_i}` as described in step 3 of
    ``encode_inner_data``.

    Parameters
    ----------
    dfthc_hamiltonian : DFTHCHamiltonian
        A QUICHE DFTHCHamiltonian object containing the weights whose signs are
        needed.

    Returns
    -------
    InnerSignData
        Sign bits, indexed ``[outer_index][inner_index]``, with 1 for a negative
        coefficient.
    """
    signs = inner_qrom_coefficients(dfthc_hamiltonian) < 0
    return InnerSignData(tuple(tuple(row) for row in signs.astype(int).tolist()))


def _tail_eigendecomposition(
    dfthc_hamiltonian: DFTHCHamiltonian,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Diagonalise the sum-of-squares one body matrix in the order of the tail terms.

    Calculate the eigenvalues and eigenvectors of the sum-of-squares one body
    matrix (eq. (26) of [Low2025]_). Non-negative eigenvalues give the :math:`D_1`
    terms and negative ones the :math:`Q_1` terms, which are flagged by
    `G_1` = 1 ([Low2025]_, appendix B). As in eq. (B4), the :math:`D_1` terms
    come first.

    Parameters
    ----------
    dfthc_hamiltonian : DFTHCHamiltonian
        A QUICHE DFTHCHamiltonian object containing the factors.

    Returns
    -------
    eigenvalues : NDArray[np.float64]
        The eigenvalues :math:`\varepsilon_j` in descending order, of shape ``(N,)``.
    eigenvectors : NDArray[np.float64]
        The eigenvectors, of shape ``(N, N)``, with row :math:`j` the eigenvector of
        :math:`\varepsilon_j`.

    References
    ----------
    .. [Low2025] G. H. Low et al., "Fast Quantum Simulation of Electronic Structure
        by Spectral Amplification", Phys. Rev. X, vol. 15, no. 4, p. 041016,
        Oct. 2025.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(dfthc_hamiltonian.sos_one_body())

    # `np.linalg.eigh` sorts in ascending order, so reversing puts the D_1 terms
    # first (eq. (B4)).
    eigenvalues = eigenvalues[::-1]

    # Reverse eigenvectors to match. Transpose because `givens_angles` takes
    # one vector per row.
    eigenvectors = eigenvectors[:, ::-1].T

    return eigenvalues, eigenvectors


def tail_qrom_angles(
    dfthc_hamiltonian: DFTHCHamiltonian,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """
    Compute the Givens rotation angles and `G_1` bits loaded by ``InnerQROMTail``.

    Applies :func:`givens_angles` to the eigenvectors of the sum-of-squares one body
    matrix (eq. (26) of [Low2025]_). Non-negative eigenvalues give the :math:`D_1`
    terms and negative ones the :math:`Q_1` terms, which are flagged by
    `G_1` = 1 ([Low2025]_, appendix B). As in eq. (B4), the :math:`D_1` terms
    come first.

    Parameters
    ----------
    dfthc_hamiltonian : DFTHCHamiltonian
        A QUICHE DFTHCHamiltonian object containing the one body term that
        needs to be encoded into angles.

    Returns
    -------
    radian_angles : NDArray[np.float64]
        An array of rotation (Givens) angles in radians of shape ``(N, N-1)``.
    negative : NDArray[np.bool_]
        The `G_1` bit of each term, of shape ``(N,)``.

    References
    ----------
    .. [Low2025] G. H. Low et al., "Fast Quantum Simulation of Electronic Structure
        by Spectral Amplification", Phys. Rev. X, vol. 15, no. 4, p. 041016,
        Oct. 2025.
    """
    eigenvalues, eigenvectors = _tail_eigendecomposition(dfthc_hamiltonian)

    # `G_1` = 1 flags Q_1 terms, which have negative eigenvalues.
    return givens_angles(eigenvectors), eigenvalues < 0


def rotation_qrom_angles(dfthc_hamiltonian: DFTHCHamiltonian) -> NDArray[np.float64]:
    """
    Compute the Givens rotation angles loaded by ``RotationQROM``.

    Applies :func:`givens_angles` to the ``unit_vectors`` of a DFTHC Hamiltonian,
    giving the basis rotation angles for every unit vector :math:`u_b^{(r)}`
    ([Low2025]_, appendix 5B).

    Parameters
    ----------
    dfthc_hamiltonian : DFTHCHamiltonian
        A QUICHE DFTHCHamiltonian object containing the factors that
        need to be encoded into angles.

    Returns
    -------
    NDArray[np.float64]
        An array of rotation (Givens) angles in radians of shape ``(R, B, N-1)``.

    References
    ----------
    .. [Low2025] G. H. Low et al., "Fast Quantum Simulation of Electronic Structure
        by Spectral Amplification", Phys. Rev. X, vol. 15, no. 4, p. 041016,
        Oct. 2025.
    """
    return givens_angles(dfthc_hamiltonian.unit_vectors)


def quantise_angles(
    radian_angles: ArrayLike, num_bits: int, *, rng: np.random.Generator | None = None
) -> NDArray[np.int64]:
    r"""
    Encode the radian angles as integers.

    Each angle ``theta`` in ``radian_angles`` is reduced modulo ``2*pi``,
    expressed as a fraction ``x`` of ``4*pi``, and scaled onto a grid of
    ``2**num_bits`` points:

    .. math::

        \begin{aligned}
            x &= \frac{\theta \bmod 2\pi}{4\pi} \in \left[0, \tfrac{1}{2}\right), \\
            q &= \mathrm{round}\left(x \, 2^{b}\right), \\
            n &= q \bmod 2^{b-1}.
        \end{aligned}

    The result ``n`` is the encoded integer, so each entry occupies at most
    ``num_bits - 1`` bits.
    Period ``4*pi`` follows the [Qualtran]_ phase gradient convention.

    Parameters
    ----------
    radian_angles : ArrayLike
        An array-like object containing radian angles, as floats.
    num_bits : int
        Number of bits used to encode each angle.
    rng : np.random.Generator, optional
        Random number generator for unbiased rounding ([Low2025]_, appendix D).
        If None (default), angles are rounded to the nearest integer.

    Returns
    -------
    NDArray[np.int64]
        Integer encodings of the angles, with the same shape as ``radian_angles``.
        Each entry lies in ``[0, 2**(num_bits - 1))``.

    Raises
    ------
    ValueError
        If `num_bits` < 2.
    ValueError
        If angles are NaN or infinite.

    References
    ----------
    .. [Low2025] G. H. Low et al., "Fast Quantum Simulation of Electronic Structure
        by Spectral Amplification", Phys. Rev. X, vol. 15, no. 4, p. 041016,
        Oct. 2025.
    .. [Qualtran] https://qualtran.readthedocs.io/en/latest/bloqs/rotations/rz_via_phase_gradient.html
    """
    if num_bits < 2:
        error_msg = f"`num_bits` must be at least 2, got {num_bits}."
        raise ValueError(error_msg)

    radian_angles = np.asarray(radian_angles, dtype=float)
    if not np.all(np.isfinite(radian_angles)):
        error_msg = "`radian_angles` must be finite, got NaN or infinite values."
        raise ValueError(error_msg)

    fractional_angle_values = np.mod(radian_angles, 2 * np.pi) / (4 * np.pi)
    scaled_angles = fractional_angle_values * 2**num_bits
    if rng is None:
        rounded_angles = np.rint(scaled_angles)
    else:
        # Round up with probability equal to the fractional part, so that the
        # expected value of the rounded integer is the unrounded value.
        dither = rng.random(scaled_angles.shape)
        rounded_angles = np.floor(scaled_angles + dither)
    return np.mod(rounded_angles.astype(np.int64), 2 ** (num_bits - 1))


def pack_integers(integer_angles: ArrayLike, num_bits: int) -> int:
    r"""
    Pack an integer array into a single binary word.

    The ``num_bits``-bit integers ``q_0, ..., q_{K-1}`` are concatenated into
    one ``K * num_bits``-bit integer ``W``, with ``q_0`` in the most significant bits:

     .. math::

        W = \sum_{k=0}^{K-1} q_k * 2^{b * (K - 1 - k)},

    where :math:`b` is ``num_bits``.

    This is the bit string loaded into a register holding ``K`` consecutive
    ``num_bits``-bit angles.

    Parameters
    ----------
    integer_angles : ArrayLike
        An array-like object containing angles, encoded as integers in
        ``[0, 2**num_bits)``.
    num_bits : int
        Number of bits used to encode each angle.

    Returns
    -------
    int
        Python ``int`` holding the ``K`` integers packed into one
        word, with the first in the most significant bits.

    Raises
    ------
    ValueError
        If entries in the array of angles don't match `num_bits`.
    """
    values = np.asarray(integer_angles).tolist()
    if any(not 0 <= value < 2**num_bits for value in values):
        error_msg = f"Entries must be in [0, 2**{num_bits}) to fit in the word."
        raise ValueError(error_msg)
    word = 0
    for value in values:
        word = (word << num_bits) | value
    return word


def _alias_tables(
    weights: NDArray[np.float64],
    num_bits_keep: int,
    *,
    rng: np.random.Generator | None,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    r"""
    Build an alias table for each row of non-negative weights.

    1. Spread :math:`M = L 2^{b_k}` bins over the :math:`L` entries of a row, with
       :math:`b_k` = ``num_bits_keep``. With the cumulative fractions
       :math:`P_i = \sum_{j < i} w_j / \sum_j w_j` and an offset :math:`u` shared
       by the whole row, entry :math:`i` gets

       .. math::

            n_i = \lfloor M P_{i+1} + u \rfloor - \lfloor M P_i + u \rfloor

       bins. Every :math:`n_i \geq 0`, :math:`\sum_i n_i = M`, and each
       :math:`n_i` is within one bin of :math:`M |c_i| / \sum_j |c_j|`. With
       :math:`u = 1/2` the cumulative counts are rounded to the nearest bin. With
       :math:`u` uniform in :math:`[0, 1)` the counts are unbiased,
       :math:`\mathbb{E}[n_i] = M |c_i| / \sum_j |c_j|` ([Low2025]_, appendix D).

    2. Build the alias table, :math:`\mathrm{alt}_i` and :math:`\mathrm{keep}_i`,
       from the bin counts with ``preprocess_probabilities_for_reversible_sampling``
       ([Qualtran]_). The counts are whole numbers adding up to :math:`M`, so
       entry :math:`i` is sampled with probability exactly :math:`n_i / M`.

    Parameters
    ----------
    weights : NDArray[np.float64]
        An array of shape ``(num_rows, L)`` containing non-negative weights, with
        at least one non-zero entry in each row.
    num_bits_keep : int
        Number of bits for the keep probability.
    rng : np.random.Generator or None
        Random number generator for the offset of each row. If None, the offset
        is 1/2.

    Returns
    -------
    alt : NDArray[np.int64]
        The alternative indices, of shape ``(num_rows, L)``.
    keep : NDArray[np.int64]
        The keep numerators, of shape ``(num_rows, L)``, each in
        ``[0, 2**num_bits_keep)``.
    """
    num_rows, num_entries = weights.shape
    num_bins = num_entries * 2**num_bits_keep

    # Step 1: cumulative distribution of shape (num_rows, L).
    cumulative = np.cumsum(weights, axis=1)
    fractions = cumulative / cumulative[:, -1:]
    offsets = np.full((num_rows, 1), 0.5) if rng is None else rng.random((num_rows, 1))

    bin_edges = np.floor(fractions * num_bins + offsets)
    bin_counts = np.diff(bin_edges, axis=1, prepend=0)

    # Step 2: the alias table of each row.
    alt = np.empty((num_rows, num_entries), dtype=np.int64)
    keep = np.empty((num_rows, num_entries), dtype=np.int64)
    for row, row_counts in enumerate(bin_counts):
        alt[row], keep[row], _ = preprocess_probabilities_for_reversible_sampling(
            row_counts.tolist(), sub_bit_precision=num_bits_keep
        )
    return alt, keep


def encode_outer_data(
    weights: ArrayLike,
    num_bits_keep: int,
    *,
    rng: np.random.Generator | None = None,
) -> OuterData:
    r"""
    Encode non-negative weights as the alias sampling data loaded by the outer QROAM.

    The :math:`L = RC + N` weights :math:`\omega_{x_o}` of ``outer_qrom_weights``
    are alias sampled ([Low2025]_, appendix B, step 2), with a keep register of
    :math:`b_{k1}` = ``num_bits_keep`` bits. The bins and the alias table are built
    as in steps 1 and 2 of :func:`encode_inner_data`, with :math:`M = L 2^{b_{k1}}`
    bins and one offset :math:`u` for all the weights. Outer index :math:`x_o` is
    then sampled with probability

    .. math::

        \tilde{p}_{x_o} = \frac{1}{M} \left( \mathrm{keep}_{x_o}
        + \sum_{y \,:\, \mathrm{alt}_y = x_o} \left( 2^{b_{k1}} - \mathrm{keep}_y
        \right) \right),

    within :math:`1 / M` of :math:`\omega_{x_o} / \sum_y \omega_y`. The weights
    are non-negative, so there is no sign bit, and :math:`\mathrm{alt}_{x_o}` and
    :math:`\mathrm{keep}_{x_o}` are kept as a pair: the outer QROAM loads them into
    separate registers.

    Parameters
    ----------
    weights : ArrayLike
        An array-like object of shape ``(R * C + N,)`` containing the non-negative
        weights, as floats.
    num_bits_keep : int
        Number of bits for the keep probability, :math:`b_{k1}` in [Low2025]_.
    rng : np.random.Generator, optional
        Random number generator for unbiased rounding ([Low2025]_, appendix D).
        If None (default), the cumulative bin counts are rounded to the nearest
        integer.

    Returns
    -------
    OuterData
        ``(alt, keep)`` pairs, indexed ``[outer_index]``, with ``alt`` in
        ``[0, R * C + N)`` and ``keep`` in ``[0, 2**num_bits_keep)``.

    Raises
    ------
    ValueError
        If `num_bits_keep` < 1.
    ValueError
        If weights are NaN or infinite.
    ValueError
        If any weight is negative.
    ValueError
        If every weight is zero.

    References
    ----------
    .. [Low2025] G. H. Low et al., "Fast Quantum Simulation of Electronic Structure
        by Spectral Amplification", Phys. Rev. X, vol. 15, no. 4, p. 041016,
        Oct. 2025.
    """
    if num_bits_keep < 1:
        error_msg = f"`num_bits_keep` must be at least 1, got {num_bits_keep}."
        raise ValueError(error_msg)

    weights = np.asarray(weights, dtype=float)
    if not np.all(np.isfinite(weights)):
        error_msg = "`weights` must be finite, got NaN or infinite values."
        raise ValueError(error_msg)

    if np.any(weights < 0):
        error_msg = "`weights` must be non-negative."
        raise ValueError(error_msg)

    if not np.any(weights):
        error_msg = "`weights` must have a non-zero entry."
        raise ValueError(error_msg)

    # The weights form a single row, sampled with one alias table.
    alt, keep = _alias_tables(weights[np.newaxis], num_bits_keep, rng=rng)
    return OuterData(tuple(zip(alt[0].tolist(), keep[0].tolist(), strict=True)))


def encode_inner_data(
    coefficients: ArrayLike,
    num_bits_keep: int,
    *,
    rng: np.random.Generator | None = None,
) -> InnerData:
    r"""
    Encode signed coefficients as the alias sampling words loaded by the inner QROM.

    Each row of ``coefficients`` holds the :math:`L = B + 1` coefficients
    :math:`c_i` of one SF term. They are alias sampled over their magnitudes
    :math:`|c_i|` ([Low2025]_, appendix B, step 4), with a keep register of
    :math:`b_{k2}` = ``num_bits_keep`` bits.

    1. Spread :math:`M = L 2^{b_{k2}}` bins over the entries, in proportion to
       :math:`|c_i|`. The cumulative bin counts are rounded to the nearest bin or,
       with `rng`, at random so that the counts are unbiased ([Low2025]_,
       appendix D). Each count is within one bin of :math:`M |c_i| / \sum_j |c_j|`.

    2. Build the alias table, :math:`\mathrm{alt}_i` and :math:`\mathrm{keep}_i`,
       from the bin counts with ``preprocess_probabilities_for_reversible_sampling``
       ([Qualtran]_), so that each entry is sampled with probability exactly its
       count divided by :math:`M`.

    3. Add one sign bit, :math:`d_i = s_i \oplus s_{\mathrm{alt}_i}`, where
       :math:`s_i = [c_i < 0]` (:math:`s_i = 1` if :math:`c_i < 0`,
       :math:`s_i = 0` otherwise). It records whether entry :math:`i` and its alias
       have opposite signs. The sign of the sampled coefficient is then

       .. math::

           (-1)^{s_i} \, (-1)^{f d_i},

       with :math:`f = 1` if the alias is swapped in and :math:`f = 0` otherwise.
       The two factors are applied in different places:

       - :math:`(-1)^{f d_i}` by a CZ on :math:`f` and the loaded bit :math:`d_i`;
       - :math:`(-1)^{s_i}` by the phase fixup of the measurement-based erasure
         ([Low2025]_, appendix B, step 8), using the classical bits of
         ``inner_qrom_signs``, at no extra cost.

    4. Pack each entry into one word, with :math:`\mathrm{alt}_i` in the most
       significant bits: :math:`(\mathrm{alt}_i, \mathrm{keep}_i, d_i)`.

    Parameters
    ----------
    coefficients : ArrayLike
        An array-like object of shape ``(R * C, B + 1)`` containing the signed
        coefficients, as floats.
    num_bits_keep : int
        Number of bits for the keep probability, :math:`b_{k2}` in [Low2025]_.
    rng : np.random.Generator, optional
        Random number generator for unbiased rounding ([Low2025]_, appendix D).
        If None (default), the cumulative bin counts are rounded to the nearest
        integer.

    Returns
    -------
    InnerData
        Packed alias sampling words, indexed ``[outer_index][inner_index]``. Each
        word is a Python ``int`` of :math:`\lceil \log(B + 1) \rceil + b_{k2} + 1`
        bits.

    Raises
    ------
    ValueError
        If `num_bits_keep` < 1.
    ValueError
        If coefficients are NaN or infinite.
    ValueError
        If any row of coefficients is entirely zero.

    References
    ----------
    .. [Low2025] G. H. Low et al., "Fast Quantum Simulation of Electronic Structure
        by Spectral Amplification", Phys. Rev. X, vol. 15, no. 4, p. 041016,
        Oct. 2025.
    .. [Qualtran] https://qualtran.readthedocs.io/en/latest/bloqs/state_preparation/state_preparation_alias_sampling.html
    """
    if num_bits_keep < 1:
        error_msg = f"`num_bits_keep` must be at least 1, got {num_bits_keep}."
        raise ValueError(error_msg)

    coefficients = np.asarray(coefficients, dtype=float)
    if not np.all(np.isfinite(coefficients)):
        error_msg = "`coefficients` must be finite, got NaN or infinite values."
        raise ValueError(error_msg)

    if not np.all(np.any(coefficients, axis=-1)):
        error_msg = "Each row of `coefficients` must have a non-zero entry."
        raise ValueError(error_msg)

    # Steps 1 and 2: the alias table of each row.
    alt, keep = _alias_tables(np.abs(coefficients), num_bits_keep, rng=rng)

    words = []
    for row, row_alt, row_keep in zip(coefficients, alt, keep, strict=True):
        # Step 3: sign bit d_i.
        sign = (row < 0).astype(np.int64)
        swap_sign = sign ^ sign[row_alt]

        # Step 4: pack (alt, keep, d) into 1 word.
        row_words = (row_alt << (num_bits_keep + 1)) | (row_keep << 1) | swap_sign
        words.append(tuple(row_words.tolist()))

    return InnerData(tuple(words))


def encode_tail_data(
    radian_angles: ArrayLike,
    negative: ArrayLike,
    num_bits: int,
    *,
    rng: np.random.Generator | None = None,
) -> TailData:
    """
    Encode the Givens rotation angles and `G_1` bits as words loaded by the tail QROM.

    Quantises and packs the angles of each :math:`D_1/Q_1` term as
    :func:`encode_rotation_data` does, and pairs each word with its `G_1` bit,
    as expected by ``InnerQROMTail``.

    Parameters
    ----------
    radian_angles : ArrayLike
        An array-like object of shape ``(N, N-1)`` containing radian angles, as floats.
    negative : ArrayLike
        An array-like object of shape ``(N,)`` containing the `G_1` bits.
    num_bits : int
        Number of bits used to encode each angle.
    rng : np.random.Generator, optional
        Random number generator for unbiased rounding ([Low2025]_, appendix D).
        If None (default), angles are rounded to the nearest integer.

    Returns
    -------
    TailData
        ``(rotations, G_1)`` pairs, indexed ``[outer_index - RC]``. Each rotation word
        is a Python ``int`` of ``(N - 1) * num_bits`` bits, with the first angle in
        the most significant bits.
    """
    integers = quantise_angles(radian_angles, num_bits, rng=rng)
    return TailData(
        tuple(
            (pack_integers(angles, num_bits), int(flag))
            for angles, flag in zip(integers, np.asarray(negative), strict=True)
        )
    )


def encode_rotation_data(
    radian_angles: ArrayLike, num_bits: int, *, rng: np.random.Generator | None = None
) -> RotationData:
    """
    Encode Givens rotation angles as the words loaded by the rotation QROM.

    Takes an array-like object containing radian angles as floats and quantises the
    angles to integers, before subsequently packing the last axis into binary words.
    The words are returned as nested tuples of Python integers, as expected by
    ``RotationQROM``.

    Parameters
    ----------
    radian_angles : ArrayLike
        An array-like object containing radian angles, as floats.
    num_bits : int
        Number of bits used to encode each angle.
    rng : np.random.Generator, optional
        Random number generator for unbiased rounding ([Low2025]_, appendix D).
        If None (default), angles are rounded to the nearest integer.

    Returns
    -------
    RotationData
        Packed rotation words, indexed ``[rank][inner_index]``. Each word is a Python
        ``int`` of ``(N - 1) * num_bits`` bits, with the first angle in the most
        significant bits.
    """
    integers = quantise_angles(radian_angles, num_bits, rng=rng)
    return RotationData(
        tuple(
            tuple(pack_integers(angles, num_bits) for angles in row) for row in integers
        )
    )
