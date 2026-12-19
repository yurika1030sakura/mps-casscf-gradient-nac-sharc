# Extra benchmarks: results (generated 2026-12-19T13:11:10)

Groups: lif (ok), basis (ok)

Conventions: reference = FCI-based SA-CASSCF (exact CI; PySCF SA-CASSCF gradient and NAC modules) at the same geometry, basis, active space and state weights as the MPS calculation. Gradient error = largest absolute Cartesian component of (MPS - reference) in Eh/a0. NAC error = Euclidean norm of (MPS - reference) after one global sign alignment. rho = relative true residual of the response equations, ||H x - b|| / ||b||. M = state bond dimension, M_z = response bond dimension. The reference NAC is PySCF state=(0,1), <1|d0/dR>, with the CSF term, not multiplied by the energy gap. Two points of each response history are reported and named as such: the first stored iterate with rho <= 1e-5 (selected after the fact from the stored history) and the actual end point (last stored iterate with the recorded stop reason: converged, stalled, max_iter, or a signal). FCI quality is reported as measured (CI eigen-residuals, orbital gradient, CG convergence flags).

## LiF ionic/covalent 1Σ+ avoided crossing (SA-2)

Li at the origin, F on +z; 6-31+G*; sigma-only CAS(2,2) (F 2pσ, Li 2s; every π orbital inactive, so both states are 1Σ+); SA-2 equal weights; state M = 64, response M_z = 128, tolerance 1e-09 or stall (window 3, factor 2); every FGMRES iterate assembled. Reference: FCI-based SA-CASSCF from the DMRG orbitals (PySCF gradient and NAC modules). The MPS is exact for this active space, so every deviation comes from the response residual; the scan tests how the residual-to-error relation behaves as the S0/S1 gap closes.

Smallest SA-2 gap on the grid: 0.026497 Eh at R = 4.31 Å (21/21 points with energies).

- grad E0 final: largest error 1.11e-11 at R = 3.00 Å over 21 points.
- grad E0 at the first iterate with ρ ≤ 1e-5: largest error 9.45e-11 at R = 3.00 Å; error/ρ from 1.3e-04 to 4.3e-02.
- d01 final: largest error 1.41e-09 at R = 4.10 Å over 21 points.
- d01 at the first iterate with ρ ≤ 1e-5: largest error 1.49e-09 at R = 4.10 Å; error/ρ from 7.5e-04 to 4.5e-01.
- grad E1 final: largest error 1.11e-11 at R = 3.00 Å over 21 points.
- grad E1 at the first iterate with ρ ≤ 1e-5: largest error 9.45e-11 at R = 3.00 Å; error/ρ from 1.3e-04 to 4.3e-02.

Errors: gradients = largest Cartesian deviation (Eh/a0); NAC = Euclidean norm after one sign choice (1/a0). Each cell: first iterate with ρ ≤ 1e-5 (ρ, iteration) / last iterate (ρ).

| R (Å) | ΔE (Eh) | ‖d01‖ FCI | ∇E0 error | ∇E1 error | d01 error | status |
|---|---|---|---|---|---|---|
| 3.00 | 0.07142 | 0.1658 | 9.45e-11 (8.5e-08, it 2) / 1.11e-11 (1.5e-15) | 9.45e-11 (8.5e-08, it 2) / 1.11e-11 (1.6e-15) | 3.73e-10 (1.4e-08, it 2) / 8.92e-11 (9.8e-16) | done |
| 3.50 | 0.04472 | 0.2679 | 2.21e-11 (5.3e-08, it 2) / 2.29e-13 (2.0e-15) | 2.21e-11 (5.3e-08, it 2) / 2.28e-13 (2.7e-15) | 1.11e-10 (4.6e-09, it 2) / 3.52e-11 (1.2e-15) | done |
| 3.80 | 0.03387 | 0.3886 | 7.71e-12 (4.6e-08, it 2) / 1.43e-12 (5.9e-15) | 7.71e-12 (4.6e-08, it 2) / 1.43e-12 (3.6e-15) | 1.07e-09 (4.8e-09, it 2) / 9.15e-10 (1.5e-15) | done |
| 4.00 | 0.02921 | 0.4699 | 2.30e-12 (1.7e-08, it 2) / 5.48e-14 (1.8e-15) | 2.30e-12 (1.7e-08, it 2) / 5.48e-14 (4.2e-15) | 1.12e-10 (3.8e-09, it 2) / 4.38e-12 (1.4e-15) | done |
| 4.10 | 0.02774 | 0.4949 | 6.00e-12 (7.4e-09, it 2) / 7.24e-12 (1.6e-15) | 6.00e-12 (7.4e-09, it 2) / 7.24e-12 (1.8e-15) | 1.49e-09 (3.3e-09, it 2) / 1.41e-09 (1.1e-15) | done |
| 4.15 | 0.02722 | 0.5007 | 6.60e-12 (4.9e-09, it 2) / 7.50e-12 (1.4e-15) | 6.60e-12 (4.9e-09, it 2) / 7.50e-12 (1.4e-15) | 1.27e-09 (3.0e-09, it 2) / 1.19e-09 (6.7e-16) | done |
| 4.20 | 0.02685 | 0.5015 | 5.96e-13 (3.3e-09, it 2) / 4.58e-14 (2.3e-15) | 5.96e-13 (3.3e-09, it 2) / 4.53e-14 (1.6e-15) | 6.96e-11 (2.8e-09, it 2) / 9.02e-12 (1.1e-15) | done |
| 4.25 | 0.02661 | 0.4972 | 4.54e-13 (2.2e-09, it 2) / 6.50e-15 (1.7e-15) | 4.54e-13 (2.2e-09, it 2) / 6.03e-15 (1.5e-15) | 5.17e-11 (2.6e-09, it 2) / 1.05e-12 (1.4e-15) | done |
| 4.28 | 0.02653 | 0.4923 | 3.45e-13 (1.7e-09, it 2) / 1.13e-14 (9.8e-16) | 3.45e-13 (1.7e-09, it 2) / 1.14e-14 (1.8e-15) | 4.94e-11 (2.4e-09, it 2) / 4.20e-12 (1.3e-15) | done |
| 4.31 | 0.02650 | 0.4856 | 3.52e-13 (1.3e-09, it 2) / 7.18e-14 (2.1e-15) | 3.52e-13 (1.3e-09, it 2) / 7.20e-14 (1.4e-15) | 4.09e-11 (2.3e-09, it 2) / 8.15e-13 (1.1e-15) | done |
| 4.34 | 0.02651 | 0.4774 | 2.91e-13 (1.0e-09, it 2) / 7.21e-14 (1.7e-15) | 2.91e-13 (1.0e-09, it 2) / 7.19e-14 (1.7e-15) | 3.78e-11 (2.2e-09, it 2) / 2.32e-12 (1.8e-15) | done |
| 4.37 | 0.02656 | 0.4677 | 1.60e-13 (7.7e-10, it 2) / 1.60e-13 (7.7e-10) | 1.60e-13 (7.7e-10, it 2) / 1.60e-13 (7.7e-10) | 3.49e-11 (2.1e-09, it 2) / 3.65e-12 (1.0e-15) | done |
| 4.40 | 0.02666 | 0.4568 | 2.78e-13 (5.8e-10, it 2) / 2.78e-13 (5.8e-10) | 2.77e-13 (5.8e-10, it 2) / 2.77e-13 (5.8e-10) | 2.38e-11 (2.0e-09, it 2) / 3.55e-12 (1.1e-15) | done |
| 4.45 | 0.02690 | 0.4364 | 7.33e-14 (3.5e-10, it 2) / 7.33e-14 (3.5e-10) | 7.31e-14 (3.5e-10, it 2) / 7.31e-14 (3.5e-10) | 2.34e-11 (1.8e-09, it 2) / 1.58e-12 (1.2e-15) | done |
| 4.50 | 0.02723 | 0.4139 | 3.40e-14 (1.9e-10, it 2) / 3.40e-14 (1.9e-10) | 3.43e-14 (1.9e-10, it 2) / 3.43e-14 (1.9e-10) | 1.64e-11 (1.6e-09, it 2) / 7.90e-13 (2.0e-15) | done |
| 4.60 | 0.02815 | 0.3657 | 3.72e-14 (2.1e-11, it 2) / 3.72e-14 (2.1e-11) | 3.68e-14 (2.1e-11, it 2) / 3.68e-14 (2.1e-11) | 8.55e-12 (1.4e-09, it 2) / 1.95e-12 (1.6e-15) | done |
| 4.80 | 0.03069 | 0.2726 | 7.89e-14 (7.1e-11, it 2) / 7.89e-14 (7.1e-11) | 7.94e-14 (7.1e-11, it 2) / 7.94e-14 (7.1e-11) | 2.46e-12 (9.1e-10, it 2) / 2.46e-12 (9.1e-10) | done |
| 5.00 | 0.03378 | 0.1982 | 6.19e-14 (6.2e-11, it 2) / 6.19e-14 (6.2e-11) | 6.20e-14 (6.2e-11, it 2) / 6.20e-14 (6.2e-11) | 5.30e-13 (6.0e-10, it 2) / 5.30e-13 (6.0e-10) | done |
| 5.50 | 0.04202 | 0.0904 | 7.56e-15 (1.7e-11, it 2) / 7.56e-15 (1.7e-11) | 7.60e-15 (1.7e-11, it 2) / 7.60e-15 (1.7e-11) | 2.12e-12 (1.9e-10, it 2) / 2.12e-12 (1.9e-10) | done |
| 6.00 | 0.04971 | 0.0440 | 1.33e-13 (3.1e-12, it 2) / 1.33e-13 (3.1e-12) | 1.33e-13 (3.1e-12, it 2) / 1.33e-13 (3.1e-12) | 5.26e-13 (4.7e-11, it 2) / 5.26e-13 (4.7e-11) | done |
| 7.00 | 0.06229 | 0.0118 | 1.09e-16 (7.4e-14, it 2) / 1.09e-16 (7.4e-14) | 2.63e-16 (7.4e-14, it 2) / 2.63e-16 (7.4e-14) | 1.58e-15 (2.1e-12, it 2) / 1.58e-15 (2.1e-12) | done |

## Basis-set check: C8H10 π CAS(8,8)/6-31G*, SA-3, vs FCI-based SA-CASSCF

All-trans C8H10 (same construction as the STO-3G polyenes), π active space selected by reflection parity in the 6-31G* basis, three singlet roots with equal weights, reference M = 128 (no truncation for CAS(8,8)). MPS responses at M_z = 256: production run to ρ ≤ 1e-5 (at most 10 iterations) and a tight run to 1e-8 (at most 12 iterations, stall rule, warm start from the production solution).

### C8H10 π CAS(8,8)/6-31G*

Reference: pass, basis 6-31g*, M = 128, orbital gradient 6.53e-09. FCI: complete, 4900 determinants, CASSCF qualified = True, orbital gradient 6.40e-11, largest CI eigen-residual 7.35e-08 Eh, CG converged = {'grad_s0': True, 'nac_01': True, 'grad_s1': True}.

E(DMRG) − E(FCI-based SA-CASSCF) per state (Eh): -1.62e-10, -1.74e-10, 3.40e-10

| quantity | production: first ρ ≤ 1e-5 | production end point | tight end point | tight rel. L2 | wall prod / tight (min) | status |
|---|---|---|---|---|---|---|
| grad E0 | 6.56e-08 (3.1e-06, it 4) | 6.56e-08 (ρ 3.1e-06, converged) | 7.05e-10 (ρ 2.9e-09, converged) | 2.42e-08 | 7.9/8.1 | complete/complete |
| d01 | 3.17e-07 (1.8e-06, it 4) | 3.17e-07 (ρ 1.8e-06, converged) | 3.28e-08 (ρ 1.6e-09, converged) | 4.35e-08 | 8.8/8.8 | complete/complete |
| grad E1 | 2.85e-08 (1.6e-06, it 4) | 2.85e-08 (ρ 1.6e-06, converged) | 5.67e-09 (ρ 1.3e-09, converged) | 3.56e-08 | 8.0/8.4 | complete/complete |
