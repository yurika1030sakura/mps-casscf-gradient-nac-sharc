# Electronic calculations and source versions

The December production runs, bond-dimension scans, spectra and applications used engine `2b974dd010294736d36eb6ae57ea3c4654c028a0`. Its modules are in [src/dmrg_analytic_dev](../src/dmrg_analytic_dev) and [sharc_interface](../sharc_interface). Identifiers in the run records refer to the calculation snapshots. The public release has its own Git history.

The scripts use the current interpreter, repository-relative imports and the system temporary directory. The release omits site-specific launch and resubmission code. [sources.json](sources.json) records the original and distributed driver digests. The two files under [large_active_space](../benchmarks/large_active_space) retain the geometry, orbital-selection and displacement functions. Their older standalone benchmark programs were removed. The source manifests record both helper digests.

| Driver | Role |
| --- | --- |
| [pi_reference.py](pi_reference.py), [pi_displace.py](pi_displace.py) | Build an SA-DMRG-CASSCF reference and optimize displaced geometries |
| [prod_driver.py](prod_driver.py), [assemble_saved.py](assemble_saved.py) | Solve the response, store iterates, assemble a gradient or NAC, and re-evaluate saved responses |
| [fci_sacasscf.py](fci_sacasscf.py) | Optimize the C12 FCI reference and compute the three FCI derivatives |
| [p1p2](p1p2) | Frozen driver family for the C12 scan, spectra and larger-chain tests. The response driver adds the stall rule and skips redundant post-fit compression when the response dimension is smaller than the state dimension |
| [refpoint.py](refpoint.py), [elec.py](elec.py), [geo_common.py](geo_common.py) | Geometry transport, root overlaps, phase alignment, response calls and nuclear motion |
| [opt_s1_meci.py](opt_s1_meci.py), [traj_s1.py](traj_s1.py) | Planar optimization and S₁ velocity Verlet propagation. Use the archived three-root settings for the paper |
| [SHARC_PYSCF_ext.py](../sharc_interface/SHARC_PYSCF_ext.py) | SHARC file interface. The MPS response option is `dmrg-response-mode mps-krylov`. The analytic routines are in [analytic_cp_sharc.py](../sharc_interface/analytic_cp_sharc.py) |

## Starting a fresh run

Use the [C4 example](../examples/c4h6/run.py) for a complete small calculation. The larger drivers expose their settings through `--help`. [response_settings.json](../inputs/response_settings.json) indexes the scientific arguments and thread counts for 74 calculations by run directory. Supply fresh paths to `--reference` and `--out`. A reference created with `pi_reference.py` contains the native MPS files needed by the derivative driver. The three C12 tight continuations require the saved third iterate of the corresponding production calculation. Set `--warm-start` to that newly generated checkpoint. The orbital and energy files in `inputs/` alone cannot restart the solver.

The [trajectory records](../data/runs/app_v2_sa3) contain the actual settings for each path. Use three equally weighted roots, M = 256, Mz = 512 for C16 or 1024 for C20, zero initial velocities, 40 steps of 0.5 fs and a response target of 10⁻⁴ with a derivative-change tolerance of 10⁻⁶. The C16 control uses 20 steps of 0.25 fs and computes NACs every second step. Trajectories and large response calculations can require substantial memory, disk space and time.

## Historical controls

```bash
python src/materialize.py
python src/materialize.py --version cb71f7f --out build/runtime-cb71f7f
```

The first command checks SHA-256 digests. The second reconstructs the selected set of Python modules in a new directory. Identical files are shared across versions. The C4 example selects its historical modules automatically.

| Snapshot | Calculation |
| --- | --- |
| `2b974dd` | Production, scans, dynamics, reassembly and C16 S₁ precision evaluation |
| `2dd446f` | Earlier C16 S₀ and NAC response histories |
| `dbc9b1a` | Intermediate C20 restart |
| `cb71f7f` | C4 and C8 vector comparisons, C16 tight S₀ and NAC arrays, early C20 responses |
| `bfe7d80` | Matched C8 flexible and Schur solver timings |
| `da4607a` | C20, C24 and C30 reference calculations |
| `78c5875` | C8 and C16 reference records and the H₄ control |
| `1404b87` | HeH⁺ control |

These are source snapshots for the numerical calculations. The archived MPS tensors, local scheduler configuration and build environments are excluded.
