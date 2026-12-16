# Figure arrays

The eight JSON files preserve the numerical series used to prepare the manuscript figures. The names follow the original individual plots. Their `inputs` entries are relative to the repository root. The `script` and `source_lines` fields identify the historical plotting routines. The self-contained implementation is [export_figdata.py](export_figdata.py).

```bash
python figdata/export_figdata.py --check
python figdata/export_figdata.py --out build/export
python analysis/plot.py
```

The first command verifies all eight JSON files and seven files in [geom](geom). The second writes a separate export. The last draws the numerical panels in `build/figures/`. The exporter checks printed table precision before writing. It allows floating-point roundoff in JSON and checks the geometry files byte for byte.

| Manuscript | Data | Interpretation |
| --- | --- | --- |
| 1a,b | [memory_wall_v8](memory_wall_v8.json) | Counts and GiB per double-precision vector. Filled points include the C8 calculation at Mz = M. Open points include the earlier C20 response at Mz = 2048 |
| 2a–d | [ladder](ladder.json) | C12 gradient and NAC errors, residuals and stop reasons. The four C16 central-bond counts in plot order are 41, 192, 1022 and 191 |
| 2e,f | [calibration](calibration.json) | Scatter series, residual histories, reference lines, floor choices and statistics. The last four C20 positions in panel f index successive continuation stages |
| 3a | [c16_fd_convergence](c16_fd_convergence.json) | Nine panels ordered by observable then direction. Each diamond uses the standard series. The tighter pair helps estimate the resolution |
| 3b and SI | [si_fd_c20_c24](si_fd_c20_c24.json) | Six panels ordered by chain then observable. Figure 3b transposes this grid and scales gradient differences by 10⁷. The SI scales both observables by 10⁶. The main figure also uses the Richardson fields under `not_plotted` |
| 4 | [c16_bond_resolved](c16_bond_resolved.json) and [geom](geom) | The vector CSV contains the positive S₁ gradient. Negate it for the force. The NAC retains the archived phase. Bond projections use normalized stretches |
| 5 | [application](application.json) and [minima](../data/summary/minima.json) | Minima, three state energies, gap, central BLA, NAC norm, time coupling and drift. Panels d and c of the JSON supply panels d and e of the paper |
| TOC | [toc](toc.json) | All positive calibration records and the C20 carbon NAC projected onto the same principal axes as the coordinates |

Coordinates in XYZ and in the arrows' origin columns are in Å. Atom numbering starts at one. Use a single display scale per vector field. For C16 the stored phase gives d₀₁·q<sub>BLA</sub> = +0.716291861887 bohr⁻¹. The S₁ gradient projection is −0.430020227845 Eh/bohr.
