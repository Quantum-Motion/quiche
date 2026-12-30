# Changelog

---

Changelog format based on [Keep a Changelog](https://keepachangelog.com/).
Versioning based on [Semantic Versioning](https://semver.org/).

---
<!-- changelog-unreleased-start -->

## Unreleased

### Added
- Added `FirstQuantisedHamiltonian` class, with a `from_second_quantised` constructor, wavefunction qubit counts and `to_matrix`.
- Added `quiche.chemistry.get_antisymmetric_basis` to get a basis of the physical (antisymmetric) states in first quantisation.

### Changed

### Deprecated

### Removed

### Fixed

### Security

<!-- changelog-unreleased-end -->
---
<!-- changelog-released-start -->

## 0.2.0
*Released 2026-12-15.*

### Added
- Added top-level re-exports of `DFTHCHamiltonian`, `Mapping`, `Pauli`, `PauliSum`, `PauliWord`, `QPESpec`, `QualtranBackend`, `QuESTBackend` and `SecondQuantisedHamiltonian`.
- Added `from_sparse_string`, `from_dense_string` and `to_sparse_string` to `PauliWord` and `PauliSum`, and `to_dense_string` to `PauliSum`.
- Added `to_matrix` to `Pauli`, `PauliWord` and `PauliSum`.
- Added `quiche.chemistry.get_qubit_state` to map an occupation state to the qubit basis for a given `Mapping`.
- Added `quiche.algorithms` subpackage defining state preparation (`IdentityStateprep`, `BitstringStateprep`), Hamiltonian simulation (`Trotter`, `QDRIFT`, `Qubitisation`), block encoding PREP (`AliasSampling`, `ExactRotationTree`, `QROMRotationTree`) and phase estimation (`TextbookQPE`, `IterativeQPE`, `KitaevQPE`, `NaiveQPE`) algorithms, with `from_error` constructors to build them from a target error (and failure probability for phase estimation) where supported.
- Added `quiche.algorithms.simulation.max_unaliased_time` to get the largest evolution time without phase wraparound.
- Added `QPESpecBackend` protocol usable via the `QPESpec.generate()` method, with `QualtranBackend` and `QuESTBackend` implementations for existing backends.
- Added support for `NaiveQPE` with `Trotter` and `QDRIFT` to the QuEST backend.
- Added `DFTHCHamiltonian` class for DFTHC factorisation results, with `quiche.io.dfthc_db.read` to load one from a DFTHC results database.
- Added `DFTHCBlockEncoding` and `DFTHCWalkOperator` bloqs, with `from_dfthc_hamiltonian` constructors that load the Hamiltonian's data into their QROMs and set their normalisation (`alpha`).
- Added `Trotterisation.trotter_coeffs`, `Trotterisation.trotter_indices` and `Trotterisation.rotation_sequence`.
- Added `QuESTRoutine` class for specifying and executing QuEST circuits, and `QuregLayout` describing the qubit registers it uses.
- Added QuEST debug bindings `setSeeds`, `setSeedsToDefault`, `getSeeds`, `setValidationEpsilon`, `setValidationEpsilonToDefault`, `getValidationEpsilon`, `setMaxNumReportedItems`, `setMaxNumReportedSigFigs`, `setNumReportedNewlines`, `setReportedPauliChars`, `setReportedPauliStrStyle`, `getGpuCacheSize` and `clearGpuCache`.
- Added parameter names to the QuEST bindings for `PauliStr`, `PauliStrSum`, `KrausMap`, `SuperOp`, `CompMatr1`, `CompMatr2`, `CompMatr`, `DiagMatr1`, `DiagMatr2`, `DiagMatr` and `FullStateDiagMatr`.

### Changed
- Renamed `PauliWord`'s `terms` to `paulis`.
- Renamed `PauliSum`'s `terms`, `n_terms`, `n_terms_with_identity` and `n_qubits` to `words`, `num_words`, `num_words_with_identity` and `num_qubits`.
- Changed the default string representation of `PauliWord` and `PauliSum` to the sparse string format, and renamed `PauliWord.to_str` to `to_dense_string`.
- Updated `PauliWord` to sort its `paulis` and `qubits` by increasing qubit index, and to reject negative qubit indices.
- Moved `Mapping` from `quiche.core` to `quiche.chemistry`.
- Renamed `SecondQuantisedHamiltonian`'s `electrons` to `num_electrons`, and changed `to_qubit_hamiltonian` to return a `PauliSum`.
- Changed `get_hf_state`'s argument order to `num_electrons, num_spin_orbitals`.
- Changed `get_hf_state`, `get_jw_state`, `get_parity_state` and `get_bk_state` to return tuples rather than NumPy arrays.
- Changed `QPESpec` to be frozen and to take `stateprep`, `simulation` and `estimation` algorithm instances, rejecting incompatible estimation and simulation combinations. It no longer derives routine parameters from an error budget (use the algorithms' `from_error` constructors instead).
- Renamed `QPESpec.get_composite_bloq()` to `QPESpec.to_qualtran()`, which now returns the system qubits, measured phase bits and any other ancillas as output registers instead of freeing them.
- Changed `QPESpec.to_qualtran()` and `QPESpec.to_quest()` to raise `UnsupportedAlgorithmError` (a `NotImplementedError` subclass) for unsupported algorithm combinations.
- Renamed `PauliWordRotation`'s `n_qubits` and `n_controls` to `num_qubits` and `num_controls`.
- Renamed `bloqs.QDRIFT`'s `n_qubits`, `n_controls` and `n_terms` to `num_qubits`, `num_controls` and `num_samples`.
- Changed `bloqs.QDRIFT.sampled_indices` to return a NumPy array rather than a tuple.
- Changed `bloqs.QDRIFT` to sample term counts directly, speeding up the call graph for large `num_samples` (sampled terms will differ for a given seed from previous sampling).
- Renamed `bloqs.Trotterisation`'s `n_qubits`, `n_controls` and `n_steps` to `num_qubits`, `num_controls` and `num_steps`.
- Changed `bloqs.Trotterisation`'s Suzuki-Trotter expansion to no longer merge adjacent rotations on the same term.
- Renamed the `h` and `t` fields of `bloqs.QDRIFT` and `bloqs.Trotterisation` to `sum` and `time`.
- Renamed the `quiche.resources.bloqs.state_prep` module to `stateprep`.
- Renamed `IdentityStatePrep`'s `n_qubits` to `num_qubits`.
- Renamed `PrepareFromStatePrep`'s `select_nqubits` to `num_select_qubits`.
- Renamed `bloqs.NaiveQPE`, `bloqs.KitaevQPE` and `bloqs.IterativeQPE`'s `n_simulation_qubits` and `n_estimation_bits` to `num_simulation_qubits` and `num_estimation_bits`.
- Renamed the `simulation` register of `bloqs.QDRIFT`, `bloqs.Trotterisation`, `bloqs.NaiveQPE`, `bloqs.KitaevQPE` and `bloqs.IterativeQPE` to `system`.
- Changed `bloqs.NaiveQPE`, `bloqs.KitaevQPE`, `bloqs.IterativeQPE` and `bloqs.TextbookQPE` to measure and return the results of their estimation ancillas rather than freeing them, with `bloqs.TextbookQPE` also returning any additional ancillas in an `other_ancillas` output register.
- Changed `logical_rotations_to_tgates` to take a `total_error` rather than `Errors`, and to round T gates per rotation up rather than down.
- Changed QuEST bindings to raise `QuESTError` (a `RuntimeError` subclass) on validation errors, when attempting to use a destroyed QuEST resource, or after the `QuESTEnv` has been finalised.
- Replaced `__del__` with `destroy()` on `PauliStrSum`, `Qureg`, `KrausMap`, `SuperOp`, `CompMatr`, `DiagMatr` and `FullStateDiagMatr`, and updated `QuESTEnv` to destroy all live QuEST resources when its context exits.
- Changed the `QuESTEnv` constructor to take optional keyword-only `distributed`, `gpu` and `multithreaded` flags, replacing the positional integer flags.
- Changed the `Qureg` constructor to take optional keyword-only `density`, `distributed`, `gpu` and `multithreaded` flags, and `Qureg.createForcedQureg` to take an optional keyword-only `density` flag.
- Changed the `FullStateDiagMatr` constructor to take optional keyword-only `distributed`, `gpu` and `multithreaded` flags.
- Changed the `KrausMap` and `SuperOp` matrix constructors to calculate their sizes from the matrices, so they no longer have to be passed in.
- Changed `QuESTEnv.isInit` to return a `bool`.

### Removed
- Removed `ElectronicHamiltonian` (use `PauliSum` instead).
- Removed `HartreeFockState` (use `BitstringStateprep.hartree_fock` instead).
- Removed `PhaseEstimation` and `Simulation` enums (use the `quiche.algorithms` classes instead).
- Removed `Errors` and `quiche.dispatch.budget` (use the algorithms' `from_error` constructors instead).
- Removed `Trotterisation.get_coeffs_indices()` (use `trotter_coeffs` and `trotter_indices` instead).
- Removed `SimulationRoutine` (use `QuESTRoutine` instead, which `QPESpec.to_quest()` now returns).
- Removed the `quiche.simulation.estimation` and `quiche.simulation.state_prep` modules.
- Removed the `sync` binding methods from `KrausMap`, `SuperOp`, `CompMatr`, `DiagMatr` and `FullStateDiagMatr`, and `syncQuregToGpu`, `syncQuregFromGpu`, `syncSubQuregToGpu` and `syncSubQuregFromGpu` from `Qureg`.
- Removed `Qureg.createDensityQureg`, `Qureg.createForcedDensityQureg` and `Qureg.createCustomQureg` (use the `Qureg` constructor or `createForcedQureg` with `density=True`).
- Removed the incorrectly bound `Qureg.initArbitraryPureState`.

### Fixed
- Fixed `bloqs.QDRIFT` and `bloqs.Trotterisation` call graphs undercounting rotations for repeated `PauliWord`s.
- Fixed QuEST bindings exiting instead of raising on validation errors before the `QuESTEnv` is initialised, or when re-initialising a `QuESTEnv` after a failed initialisation.

---

## 0.1.0
*Released 2026-09-13.*

### Added
- Added `py.typed` marker for type checkers.
- Added `qpe::getEnergyFromTrotterPhase` and `qpe::getEnergyFromQubitisationPhase` functions for converting a QPE phase to an energy.
- Added `logical_rotations_to_tgates` to `quiche.resources` exports.
- Added `PauliSum.has_identity`, `PauliSum.n_terms_with_identity`, `PauliSum.without_identity()` and `PauliSum.split_identity()`.
- Added `SecondQuantisedHamiltonian` to `quiche.core` for electronic integrals.
- Added `quiche.io.fcidump` for reading FCIDUMP integral files.
- Added `openfermion` as a dependency.
- Added `pyquiche` package to PyPI, with prebuilt, multithreaded wheels for Linux, macOS and Windows (GPU, MPI and single/quad precision builds still require building from source).

### Changed
- Renamed `applyMultiStateControlledPhaseShift` to `applyMultiQubitStatePhaseShift` and `applyMultiStateControlledQubitPhaseFlip` to `applyMultiQubitStatePhaseFlip`.
- Changed `quiche` submodule imports to lazy imports.
- Deferred `cirq` import in `quiche.core` to `PauliWord.to_cirq()`.
- Enabled bytecode compilation for `uv` installs.
- Raised minimum build requirements to CMake 3.26, scikit-build-core 1.0, and nanobind 2.10.
- Pinned fetched C++ dependencies (QuEST, Catch2, nanobind) using checksummed release archives where applicable.
- Exposed namespaced C++ library target `quiche::quiche`.
- Moved `pyproject.toml` to the repository root.
- Improved Windows build compatibility.
- `.controlled()` on `PauliWordRotation`, `QDRIFT` and `Trotterisation` now constructs the same bloq but with `is_controlled=True` rather than a separate class.
- `PauliWordRotation` now validates its target qubit range on construction rather than on decomposition.
- Tightened `PauliWord` validation to reject repeated target qubits.
- Tightened `PauliSum` validation to require at least one term.
- Added electron and qubit count validation to `getHartreeFockStateJW`, `getHartreeFockStateBK` and `getHartreeFockStateParity`.
- Made `cloneWithoutIdentity` reject `PauliStrSum`s containing only identity terms.
- Renamed the `QuESTEnv` binding methods `syncQuESTEnv` and `isQuESTEnvInit` to `sync` and `isInit`.
- Added missing `const` qualifiers to the control arguments of `applyMultiControlledCoeffsPrep` and `applyMultiControlledPauliStrSumPrep`.
- `PauliSum.identity_coefficient` now defaults to `0.0`.
- `PauliSum.lam` is now the 1-norm of the whole operator (including the identity coefficient).
- `PauliSum.to_quest()` now includes the identity term rather than dropping it. Call `PauliSum.without_identity()` first to recover the previous behaviour.
- Changed `QDRIFT` sampling to use its own `numpy` generator, requiring an explicit integer `seed` (sampled terms will differ for a given seed from previous sampling).
- `QPESpec` now takes `seed` as a field rather than an `extras` entry (required when simulating with `QDRIFT`).
- `PrepareFromStatePrep` now exposes the phase gradient as a junk register, adding a `phase_gradient` register to the block encoding signature.
- `QDRIFT` and `Trotterisation` now reject a zero evolution time.
- Moved `quiche.hamlib` into the new `quiche.io` subpackage.
- Renamed `hamlib.get_dataset` and `hamlib.parse_hamiltonian` to `hamlib.read_dataset` and `hamlib.parse`.
- Renamed the package from `quiche` to `pyquiche` to avoid PyPI clash (the import name `quiche` is unchanged).

### Removed
- Removed the C++ Hamlib module (keeping just the Python one), along with the corresponding example and unit tests.
- Removed the `QUICHE_BUILD_HAMLIB` build flag and the HDF5 dependency for the C++ backend.
- Removed `CTRLPauliWordRotation`, `CTRLQDRIFT` and `CTRLTrotterisation` (use `.controlled()` on the corresponding bloq instead).
- Removed the (empty) `quiche.dispatch.budget.state_prep` module.
- Removed the dangling `StatePrep` entry from `quiche.core.__all__`.
- Removed `QDRIFT.sample_term_indices()` (use the `sampled_indices` property instead).

### Fixed
- Removed zero-count sub-bloqs from call graphs.
- Fixed `QDRIFT` incorrectly ignoring a `0` seed.
- Fixed Python stable-ABI wheel builds (added missing `Development.SABIModule` component).
- Fixed `get_bk_state` raising `IndexError` for single-orbital systems.
- Fixed `get_jw_state` returning its input rather than an integer array as its signature declares.
- Fixed incorrectly bound `QuESTEnv.sync` and `QuESTEnv.isInit`.
- Rebound `PauliStrSum.fromFile`, `PauliStrSum.fromReversedFile` and the `Qureg` creation methods (`createDensityQureg`, `createForcedQureg`, `createForcedDensityQureg` and `createCustomQureg`) as static methods.
- Fixed `QDRIFT` dropping the evolution time from the identity term's global phase.
- Fixed `QDRIFT` sampling from the global `random` state.
- Fixed `LCUBlockEncodingWrapper` discarding the signs of negative coefficients.
- Fixed `LCUBlockEncodingWrapper` including the phase gradient qubits in the index register for SELECT.

---

## 0.0.1
*Released 2026-06-30.*

### Added

- Initial public release

<!-- changelog-released-end -->
