# Numerical records

Run `python analysis/reproduce.py --plots` at the repository root. The command reads local files and writes derived files under `build/`. Use `numpy.load(path, allow_pickle=False)` for NPZ files. Each array contains ordinary numbers or fixed-width strings. The release keeps the original precision. NumPy reads the byte order from each array header.

Coordinates in NPZ files are in bohr. XYZ coordinates and plotted bond lengths are in angstrom. Energies are in hartree, gradients in hartree/bohr and spatial couplings in inverse bohr. Atom order is the order of the matching reference. Root indices start at zero. Bond indices in the manuscript start at one.

## Full-vector comparisons

* [C4](controls/C4) has the initial settings (52794534), tighter settings (52803993) and a second tight calculation (52813142). The initial displaced calculation failed the gradient error threshold. It is included for the reference-precision comparison. Table 1 uses 52813142 for both geometries and [the separate S₁ calculation](controls/C4/S1) for the original geometry. The displaced carbon is atom 2 with x increased by 0.01 Å.
* [C8](controls/C8) contains the full gradient, NAC and reference derivatives. The response-dimension scan uses [C8_ladder](runs/C8_ladder). Its iteration histories include residual checks without stored derivatives. Only retained vectors enter the error plots.
* [C12](runs/fci_benchmark_20261211/C12_sto3g) contains the FCI optimization record and three FCI derivative arrays, including the NAC with and without the CSF contribution. FCI reoptimized the orbitals and CI from DMRG orbitals. The `dmrg_*` calculations without the `_tight` suffix supply Table 1. The three continuations at 1024 and 45 other calculations in [P1a_C12](runs/p1p2_20261211/P1a_C12) supply the 48 points for Figure 2a–c. The stopping reason is retained for each point.
* [HeH⁺](controls/HeH_plus) and [H₄](controls/H4) are small 3-21G controls in the SI. The C30 reference contributes only to the systems and excitation tables.

For a gradient take the largest absolute Cartesian difference. For an NAC choose one sign for the entire reference vector to minimize the Euclidean distance. The coupling is ⟨Ψ₀|∇Ψ₁⟩. Reversing either electronic phase reverses the coupling. The plotted force has the opposite sign to the gradient.

## Directional checks

For each endpoint, `point.npz` supplies the displaced coordinates, direction and energies. The neighboring `result.json` records the state permutation and raw overlaps. Match the displaced columns to the reference roots and reverse a column when its diagonal overlap is negative. The signed energy and overlap differences use the positive endpoint minus the negative endpoint divided by 2h.

| Endpoint set | Points | Use |
| --- | ---: | --- |
| [C12 at M = 32](runs/p1p2_20261211/P1a_C12/M32/fd) and [M = 64](runs/p1p2_20261211/P1a_C12/M64/fd) | 16 | Finite-M derivatives at h = 0.004, 0.002 and 0.001 bohr, with a tighter pair at 0.001 |
| [C16](C16/endpoints) | 24 | Three directions, each with three standard pairs and one tighter pair. The NAC uses D₀₁ |
| [C20 energy ladder](C20/energy_fd) | 8 | Table 2 and Table 3 gradient references, with full-precision energy differences |
| [C20 overlap ladder](runs/p1p2_20261211/P2_C20_nacfd/fd) and [additional tight pair](summary/c20_nacfd/fd_extra) | 10 | Table 2 NAC reference and Figure 3b. Standard and tight points at 0.001 and 0.0005 bohr, tight points at 0.002 |
| [C24](runs/p1p2_20261211/P2_C24/fd) | 8 | Standard and tight pairs at 0.001 and 0.0005 bohr. There is no coarser pair |

For C12, C20 and C24 the overlap estimate is (D₀₁ − D₁₀)/2. For C16 and the earlier C20 energy series the three standard step sizes are 0.002, 0.001 and 0.0005 bohr. The fine Richardson estimate is [4D(h/2) − D(h)]/3 with h = 0.001 bohr. Use h = 0.002 for the coarse estimate. The C12 steps are twice as large.

The C16 unit vectors are `bla`, `central_cc` (C8–C9) and `single_cc` (the historical key for C9=C10). Positive BLA stretches odd-numbered bonds and shortens even-numbered bonds. The C16 projection references are in [S0](C16/S0), [S1](C16/S1) and [NAC](C16/NAC). Table 2 uses unrounded endpoint data. Figure 3a follows the archived plotting calculation, which reads the ten-decimal NAC step table. This accounts for the last-digit difference between the plotted and tabulated NAC extrapolations.

Use standard endpoints for the gradient extrapolations and the C16 NAC. Use tight endpoints for the C20 and C24 NACs. For C24 the signed gradient comparison is the tight minus standard central difference at the finest step. The NAC comparison is the standard minus tight Richardson estimate. A BLA projection tests one direction.

## Iterations and timing

The [production directory](runs/prod_20261211) and [C16 ground-state run](runs/C16_Mz/Mz1024) store `iterations.jsonl` and paired `derivatives/iter_NNN.json` and `.npz` files. The table selection searches the complete saved history for the first residual at most 10⁻⁵. If none qualifies, it takes the first successive change below 10⁻⁶ in every component with residual at most 10⁻³. The script aligns the NAC signs before comparing. Blank entries indicate that neither test was met. C24 uses the reported final iterates with their actual stop reasons.

Table 3 reports time through assembly of the selected derivative. Peak RSS covers the whole process. The C12 FCI time is the sum of four stages. The selected C20 S₁ gradient and NAC are iterations 2 and 3. Their last saved vectors are iterations 5 and 6. The gradient job ended on a signal and the NAC job encountered a scratch error after the saved points. Both outcomes remain in the records. Figure 3b, the SI figure and the C20 Cartesian table use the last saved vectors. The [timing records](summary/timings) also give thread counts, CPU families and job identifiers.

## Calibration and applications

The [calibration table](calibration/calibration_points.csv) indexes 78 retained results. Paths in its source column are relative to `data/`. Figure 2e displays 42 points. The error-to-residual statistics use 41 points with ρ below 0.5 and error above three times the assigned floor. The floor values are in [calibration.json](../figdata/calibration.json). The fitted range describes the sampled observables. It gives no general accuracy guarantee for a new system.

[Schmidt spectra](runs/p1p2_20261211/P1b_spectra) contain singular values and spin labels, with zero-based bond numbers. For each component normalize the squared singular values by their sum and find the first k for which the relative discarded weight is below 10⁻⁸. Figure 2d selects the response component of largest norm. The SI also reports the individual components and the maximum count over components.

[Application data](runs/app_v2_sa3) contain all 35 minimization points and 103 trajectory geometries including the initial points. Each `arrays.npz` contains `step`, `coords_bohr`, `atoms` and `e_states`. Pair each `g0`, `g1` or `nac` array with its own `*_step` identifiers. The 0.25 fs control has a gradient at every point and an NAC at every other point. Each `steps/*/point_result.json` supplies raw overlaps, signs, iteration counts and timings. The directory name `C16_opt_s1_meci` comes from the driver. Only its S₀ and S₁ minimizations enter the release.

The trajectory check rebuilds velocities from zero using velocity Verlet. It compares the mean of the two endpoint values of v·d₀₁ with (O₀₁ − O₁₀)/(2Δt) from sign-aligned adjacent overlaps. The denominator of the relative RMS difference is the RMS of the analytic midpoint series. Both 20 fs runs have 40 adjacent pairs. The half-step control checks energy drift over 5 fs. The nuclei stay on S₁ throughout. Electronic populations recorded along those paths do not measure a hopping yield.

## Supporting outputs

The [21 numerical table fragments](tables) preserve the precision printed in the manuscript and SI. The following files are written under `build/`.

| Calculation | Files |
| --- | --- |
| Systems, rotations, vertical gaps and symmetry | `systems.csv`, `symmetry.csv` |
| Signed endpoints, overlaps and extrapolation | `central_differences.csv`, `overlaps.csv`, `all_projections.csv`, `c16_prod/`, `c20_nacfd/`, `C24/` |
| Reapplications and solver histories | `reapplication.csv`, `residual_history.csv`, `c16_s1.csv`, `c20_s0.csv` |
| Calibration, finite-M differences and multiplets | `C8.csv`, `calibration.csv`, `C12/P1A_LADDER.csv`, `C12_finite_M.csv`, `multiplets.csv` |
| FCI controls, reference precision and arithmetic | `si_fci.csv`, `reference_precision.csv`, `rhs.csv` |
| Timings | `C8_cost.csv`, `C8_solvers.csv`, `C16_profile.csv`, `C16_S0_Mz*_assembly.csv`, `si_timings.csv`, `timings/` |
| Relaxation and trajectories | `minima_bonds.csv`, `trajectories.csv`, `apps/` |

File digests inside run records describe the source run unless marked as a local checksum. Some records identify original checkpoints or scratch artifacts by name. Those identifiers document provenance. The released scripts use local data and never attempt to restore the omitted files.
