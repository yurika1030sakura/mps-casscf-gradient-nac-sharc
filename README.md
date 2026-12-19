# When the Response Outgrows the State: Analytic Gradients and Nonadiabatic Couplings for State-Averaged DMRG-CASSCF

Yuli Li · Code and data for the JPC A manuscript · v2.1

The code solves the coupled orbital and configuration response equations for state-averaged DMRG-CASSCF. Each state has a separate matrix product state (MPS) for its configuration response. The state bond dimension *M* and response bond dimension *M*<sub>z</sub> can be chosen independently.

The benchmarks use all-trans polyenes in STO-3G with three equally weighted singlets and a π active space. The paper compares full Cartesian vectors with FCI-based SA-CASSCF through CAS(12,12), for C₈H₁₀ in 6-31G* and along the LiF avoided crossing in 6-31+G*. For CAS(16,16), CAS(20,20) and CAS(24,24), the finite differences test selected projections. The applications are a planar C₁₆H₁₈ relaxation and two 20 fs trajectories on S₁.

## Installation

Use Python 3.11 on Linux. The pinned environment uses PySCF 2.13.0 and block2 0.5.3. The `block2` distribution supplies the `pyblock2` module. Run commands from the repository root.

```bash
git clone --branch v2.1 https://github.com/yurika1030sakura/mps-casscf-gradient-nac-sharc.git
cd mps-casscf-gradient-nac-sharc
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For analysis of the archived data alone, the numerical checks require NumPy. Plotting also requires Matplotlib.

## C₄H₆ comparison with FCI

```bash
python examples/c4h6/run.py
```

The example reads [the input geometry and settings](inputs/C4/C4_original.json), selects and localizes the four π orbitals, and optimizes the MPS and FCI references separately from the same initial orbitals. It solves for both gradients and the S₀/S₁ nonadiabatic coupling (NAC) with the configuration-state-function contribution included. It uses two threads, *M* = 64 and *M*<sub>z</sub> = 128. It creates temporary MPS files under the system temporary directory and removes them on exit. Set `TMPDIR` to choose a scratch disk.

The release test took **158.85 seconds** on a Linux host with two CPU cores available to the process, including both optimizations and all three comparisons. Times and the last digits can vary with the machine and numerical libraries.

| Quantity | Error relative to FCI | Relative response residual |
| --- | ---: | ---: |
| S₀ gradient, largest absolute component difference | 1.16658 × 10⁻⁹ Eh/bohr | 4.11962 × 10⁻⁹ |
| S₁ gradient, largest absolute component difference | 2.26507 × 10⁻⁹ Eh/bohr | 5.30513 × 10⁻⁹ |
| S₀/S₁ NAC, Euclidean difference after one global sign choice | 1.77751 × 10⁻⁸ bohr⁻¹ | 1.35722 × 10⁻⁹ |

The example exits with a nonzero status if a numerical check fails. Add `--out build/c4` to keep the small result files in a new directory. The original and displaced C₄H₆ records used for Table 1 are in [data/controls/C4](data/controls/C4).

## Reproduce tables and figures

```bash
python analysis/reproduce.py --plots
```

This offline command reads the released arrays and run records, checks the results against the archived numbers, and writes to `build/`. The C₈H₁₀/6-31G* and LiF rows of Table 1 come from `python data/extra_benchmarks/collect.py` ([records](data/extra_benchmarks)), and the C₂₄H₂₆ *M*<sub>z</sub> = 1024 runs are in [data/runs/C24_Mz1024](data/runs/C24_Mz1024). Omit `--plots` to skip drawing. No electronic structure calculation, scheduler or network access is needed.

| Manuscript | Output in `build/` | What is recomputed |
| --- | --- | --- |
| Table 1 | `table1_fci.csv` | Errors and residuals for ten Cartesian derivatives |
| Table 2 | `table2_fd.csv`, `central_differences.csv`, `overlaps.csv` | Projections, signed differences and Richardson estimates from 66 displaced points including the C12 controls |
| Table 3 | `table3_cost.csv` | Selected iteration, error, elapsed time through assembly and peak process memory |
| Figure 1 | `figures/fig1_concept.pdf`, `systems.csv` | Polyene sizes, determinant counts, single-vector storage and measured memory |
| Figure 2 | `figures/fig2_response.pdf`, `C12/`, `multiplets.csv`, `calibration.csv` | Bond-dimension scans, Schmidt spectra and response histories |
| Figure 3 | `figures/fig3_fd.pdf`, `all_projections.csv` | Step-size convergence in three C16 directions and the C20 and C24 bond-length alternation directions |
| Figure 4 | `figures/fig4_vectors.pdf`, `symmetry.csv` | S₁ forces, NACs and projections on individual C–C stretches |
| Figure 5 | `figures/fig5_dynamics.pdf`, `minima_bonds.csv`, `trajectories.csv` | Optimized bond lengths, gaps, energy drift and time-dependent couplings |
| Supporting Information and TOC | `si_timings.csv`, `si_fci.csv`, `figures/si_fd_c20_c24.pdf`, `figures/toc.pdf` | Further controls and numerical panels |

The plotting script redraws the numerical panels. The manuscript's typesetting, conceptual diagram and molecular renderings are separate artwork. [Data guide](data/README.md) gives the iteration choices, sign conventions, SI outputs and sources. [Figure guide](figdata/README.md) maps the eight exported JSON files to the manuscript figures. To check just those exports and the seven geometry and vector files, run `python figdata/export_figdata.py --check`.

## Repository contents

| Directory | Contents |
| --- | --- |
| [src/dmrg_analytic_dev](src/dmrg_analytic_dev) | PySCF and block2 solvers, orbital and MPS response, FGMRES, residual evaluation, derivative assembly and overlap routines |
| [src/versions](src/versions) | Changed modules for the earlier C4, C8 and C16 calculations |
| [sharc_interface](sharc_interface) | SHARC interface and analytic gradient and coupling routines |
| [benchmarks](benchmarks) | Polyene geometry, orbital selection, direction definitions and reference drivers |
| [drivers](drivers) | Reference, FCI, response, displaced-point, optimization, spectrum and trajectory drivers. See [implementation notes](drivers/README.md) |
| [inputs](inputs) | XYZ geometries, orbitals, energies, finite-difference directions and response settings |
| [data](data) | Derivative vectors, endpoint summaries, calibration, timing records, spectra and application data |
| [analysis](analysis) and [figdata](figdata) | Offline collectors, checks, figure arrays, export and plotting scripts |
| [examples/c4h6](examples/c4h6) | Executable comparison starting from XYZ |

Large MPS wavefunctions, response checkpoints and scratch files are excluded. A new electronic calculation needs a fresh reference. The archived numerical analysis uses the released records directly.

The code is distributed under the [MIT license](LICENSE) except where individual files specify other terms. The SHARC-derived interface retains its [GPLv3 or later notice](sharc_interface/SHARC_PYSCF_ext.py) and [license text](sharc_interface/COPYING). SHARC is installed separately for interface use. The trajectories in this study used the supplied S₁ propagation driver.

The earlier manuscript and benchmark records remain available at [v1.1.0](https://github.com/yurika1030sakura/mps-casscf-gradient-nac-sharc/tree/v1.1.0).
