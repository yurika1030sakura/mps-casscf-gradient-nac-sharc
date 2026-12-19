# Changelog

## v2.1 (2026-12-19)

Code and data for *When the Response Outgrows the State: Analytic Gradients and Nonadiabatic Couplings for State-Averaged DMRG-CASSCF*.

- Added the comparisons with FCI-based SA-CASSCF for C₈H₁₀ in 6-31G* and for the LiF avoided crossing in 6-31+G*, with the reference, FCI and response scripts and a collector (`data/extra_benchmarks`).
- Added the C₂₄H₂₆ S₁ gradient and S₀/S₁ NAC at *M*<sub>z</sub> = 1024 (`data/runs/C24_Mz1024`).
- Updated the numerical table fragments to the submitted manuscript.

## v2.0 (2026-12-16)

Code and data for *Analytic Gradients and Nonadiabatic Couplings for State-Averaged DMRG-CASSCF up to CAS(24,24)*.

- Updated the response implementation and SHARC interface. Included the production drivers and the distinct modules used in earlier controls.
- Added the polyene geometries, displacement directions, FCI and MPS derivatives, overlap and energy endpoints, calibration records, spectra and timings.
- Added the C16 optimizations, C16 and C20 S₁ trajectories, and the C16 time-step comparison.
- Added a two-thread C₄H₆ calculation and offline scripts for the tables, figure data and numerical plots.
- Removed the earlier manuscript and unrelated benchmark records from the current tree.

## v1.x

The [v1.1.0 tag](https://github.com/yurika1030sakura/mps-casscf-gradient-nac-sharc/tree/v1.1.0) preserves the earlier manuscript, benchmark records, validation suite and release notes. The original commits remain in the repository history.
