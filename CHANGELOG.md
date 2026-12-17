<!--
SPDX-FileCopyrightText: Contributors to the Cable Thermal Model project

SPDX-License-Identifier: MPL-2.0
-->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.4.0](https://github.com/alliander-opensource/cable-thermal-model/compare/v2.3.0...v2.4.0) (2026-12-17)


### Features

* allow specification of measured screen currents ([#196](https://github.com/alliander-opensource/cable-thermal-model/issues/196)) ([90d4f1d](https://github.com/alliander-opensource/cable-thermal-model/commit/90d4f1d8d882da53d38e8d0e4d44765c79f18ee8))


### Dependencies

* bump mkdocs-material from 9.8.0 to 9.8.1 ([#189](https://github.com/alliander-opensource/cable-thermal-model/issues/189)) ([91f744e](https://github.com/alliander-opensource/cable-thermal-model/commit/91f744e9785a4200624ca26e59c6d969e0080b2d))
* bump mkdocstrings-python from 2.0.10 to 2.0.11 ([#201](https://github.com/alliander-opensource/cable-thermal-model/issues/201)) ([a736102](https://github.com/alliander-opensource/cable-thermal-model/commit/a7361024f5ba80cf387805444216b8989f9f20ca))
* bump pandas from 3.1.0 to 3.1.1 ([#191](https://github.com/alliander-opensource/cable-thermal-model/issues/191)) ([65a1f34](https://github.com/alliander-opensource/cable-thermal-model/commit/65a1f34a4d44ea536894a85e2d09926e6ed079db))
* bump pydantic from 2.14.2 to 2.14.3 ([#193](https://github.com/alliander-opensource/cable-thermal-model/issues/193)) ([4578b66](https://github.com/alliander-opensource/cable-thermal-model/commit/4578b665f7df3e75366978612134fcbaf2f75aeb))
* bump pylint from 4.1.3 to 4.1.4 ([#204](https://github.com/alliander-opensource/cable-thermal-model/issues/204)) ([dd6ad66](https://github.com/alliander-opensource/cable-thermal-model/commit/dd6ad669caaec0ff3b85337e46f4b5cf4158413b))
* bump ruff from 0.17.3 to 0.17.4 ([#192](https://github.com/alliander-opensource/cable-thermal-model/issues/192)) ([9c41be3](https://github.com/alliander-opensource/cable-thermal-model/commit/9c41be3b2161d08ad0de19dc04df9b0da13b374d))
* bump tornado from 6.6 to 6.6.1 in the uv group across 1 directory ([#194](https://github.com/alliander-opensource/cable-thermal-model/issues/194)) ([3b8bc92](https://github.com/alliander-opensource/cable-thermal-model/commit/3b8bc92f204376f345a5827e59e537d952488420))


### Miscellaneous Chores

* fix release please workflow ([#210](https://github.com/alliander-opensource/cable-thermal-model/issues/210)) ([1c79fdc](https://github.com/alliander-opensource/cable-thermal-model/commit/1c79fdc15e19db1ff2732d44a223c13c263cdeab))

## [Unreleased]

### Added

- Optional per-cable RMS screen-current scenario columns for circulating-current heating,
    retaining standards-derived eddy losses and calculated circulating losses for cables without custom currents.

### Changed

- Breaking: replace `CableScreenLossType` and `CableLayerMetrics.screen_loss_type` with
    independent `CableScreenCirculatingLossType` / `screen_circulating_loss_type` and
    `CableScreenEddyLossType` / `screen_eddy_loss_type` selections. Circuit initialization
    is now named `initialize_screen_loss_types()`. The total-factor getter remains the sum
    of the independently calculated components.

### Fixed

- Corrected the Milliken lagging eddy loss calculation to apply the correction factor to
    the base eddy factor without squaring it.

## [2.2.1](https://github.com/alliander-opensource/cable-thermal-model/compare/v2.2.0...v2.2.1) (2026-09-09)


### Miscellaneous Chores

* update workflow to publish to pipy org ([#106](https://github.com/alliander-opensource/cable-thermal-model/issues/106)) ([e98d05f](https://github.com/alliander-opensource/cable-thermal-model/commit/e98d05fc5d75f621929b7e1862fac8afbdb1abbe))

## [2.2.0](https://github.com/alliander-opensource/cable-thermal-model/compare/v2.1.1...v2.2.0) (2026-09-07)


### Features

* add initial CodeQL workflow ([#78](https://github.com/alliander-opensource/cable-thermal-model/issues/78)) ([90bd9af](https://github.com/alliander-opensource/cable-thermal-model/commit/90bd9afa513515eb3874cead2dec4379771f911e))
* make states serializable ([#88](https://github.com/alliander-opensource/cable-thermal-model/issues/88)) ([a80032e](https://github.com/alliander-opensource/cable-thermal-model/commit/a80032e51027cc12457983fb73004a3f1d4081d2))


### Bug Fixes

* file format of uv lock ([#101](https://github.com/alliander-opensource/cable-thermal-model/issues/101)) ([fd8600f](https://github.com/alliander-opensource/cable-thermal-model/commit/fd8600f2b7cf8cb65b4398073fc3f9b4f2b13490))
* fix the release please config ([#98](https://github.com/alliander-opensource/cable-thermal-model/issues/98)) ([37eefef](https://github.com/alliander-opensource/cable-thermal-model/commit/37eefefd46e1a011433a5c3be7291e9076959ef5))
* release please ([#102](https://github.com/alliander-opensource/cable-thermal-model/issues/102)) ([4accc5c](https://github.com/alliander-opensource/cable-thermal-model/commit/4accc5cea97ca987c01f7e1e89e85733be8d3bad))
* treat cables with PE insulation material as XLPE cables for screen loss function ([#86](https://github.com/alliander-opensource/cable-thermal-model/issues/86)) ([bf52607](https://github.com/alliander-opensource/cable-thermal-model/commit/bf526079f0d7e6e6d1b74582326e5df8c1b6f53a))


### Dependencies

* bump ruff from 0.15.22 to 0.16.5 ([#90](https://github.com/alliander-opensource/cable-thermal-model/issues/90)) ([c006533](https://github.com/alliander-opensource/cable-thermal-model/commit/c0065339c09ab9031ec91bb14529b7579937420c))
* bump structlog from 25.5.0 to 26.1.0 ([#89](https://github.com/alliander-opensource/cable-thermal-model/issues/89)) ([370a972](https://github.com/alliander-opensource/cable-thermal-model/commit/370a9721cad14df0fba51dd8c07acd21b7256f77))
* update uv-build requirement ([#93](https://github.com/alliander-opensource/cable-thermal-model/issues/93)) ([f389d07](https://github.com/alliander-opensource/cable-thermal-model/commit/f389d07f0fae313289907c403c8ff765d36f6350))


### Miscellaneous Chores

* add uv lock to release please PR ([#100](https://github.com/alliander-opensource/cable-thermal-model/issues/100)) ([e091729](https://github.com/alliander-opensource/cable-thermal-model/commit/e091729ced25500725e981997ba0695ced58f9d4))
* bump version ([#77](https://github.com/alliander-opensource/cable-thermal-model/issues/77)) ([5228e4e](https://github.com/alliander-opensource/cable-thermal-model/commit/5228e4e36fb57b4892173f9d6bc65e15138626f0))
* release please and trigger publishing workflow on release ([#87](https://github.com/alliander-opensource/cable-thermal-model/issues/87)) ([60c8d44](https://github.com/alliander-opensource/cable-thermal-model/commit/60c8d44fe3ca478181b2044c85ee2d0727d95146))
* update dependencies ([#84](https://github.com/alliander-opensource/cable-thermal-model/issues/84)) ([0ab52e1](https://github.com/alliander-opensource/cable-thermal-model/commit/0ab52e13ae3cf910dbfe615bccdf46d795c03d66))
* update to the new managed runners ([#80](https://github.com/alliander-opensource/cable-thermal-model/issues/80)) ([a579c16](https://github.com/alliander-opensource/cable-thermal-model/commit/a579c16801e5a528e046b0a4508ff5e4a35d3d63))

## [1.15.2] - 2026-06-23

### Added

- First release of the cable-thermal-model package.
- Dynamic cable temperature model (DKM) for computing cable temperatures with iterative heat equation approximation.
- Support for common cable types, multiple cable circuits, different soil layers, and pipes.
- Pydantic-based schemas for cable specifications and environmental inputs.
- Comprehensive documentation and examples.
- SPDX license headers and MPL-2.0 licensing.

### Features

- `CircuitType`, `BondingType`, `CircuitYReference`, `CableLayer`, `PipeFillMaterial`, `CablePosition` enums
- `PipeInputSchema`, `StaticEnvSoil`, `StaticEnvAir` configuration classes
- `ModelFactory` for creating cable temperature models
- `CableKey` for cable identification
- `StateSoil`, `StateAir` state tracking classes
- Full test coverage with pytest
- Pre-commit hooks and linting with ruff and mypy
- Poetry-based dependency management

[1.15.2]: https://github.com/alliander-opensource/cable-thermal-model/releases/tag/v1.15.2
