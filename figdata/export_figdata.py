#!/usr/bin/env python3
"""Export the eight v7 figures and PyMOL inputs. Requires Python >=3.9 and NumPy.
All inputs are local. Source line numbers identify the original plotting routines.
Run with --check to validate the distributed data without writing.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import io
import json
import re
from math import comb
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MS = ROOT / "data"
AN = MS / "summary"
RUNS = MS / "runs"
P12 = RUNS / "p1p2_20261211"
N16 = MS / "C16"
PREC = N16 / "S1"
REF = {n: ROOT / f"inputs/C{n}/reference.npz" for n in (16, 20, 24)}
VECTORS = dict(zip(("grad_s0", "grad_s1", "nac_01"),
                   [N16 / q / "derivative.npz" for q in ("S0", "S1", "NAC")]))
OPT = RUNS / "app_v2_sa3/C16_opt_s1_meci"
CAL = MS / "calibration"
C20 = AN / "c20_nacfd/C20_NAC_FD_COMPARISON.json"
C24 = AN / "c24/C24_SUMMARY.json"
TIMINGS = AN / "timings/TIMINGS.json"
EV, ANG = 27.211386245988, 0.529177210903
GRAD, NAC = "Eh/bohr", "bohr^-1"
QUANTITIES = ("grad_s0", "grad_s1", "nac_01")
DIRECTIONS = {"bla": "BLA", "central_cc": "Central C-C (C8-C9)", "single_cc": "Adjacent C=C (C9=C10)"}
STEPS = [0.002, 0.001, 0.0005]
BLUE, ORANGE, GREEN, INK = "#257de0", "#f47230", "#00b894", "#191919"
COLORS = {"C8H10": BLUE, "C16H18": ORANGE, "C20H22": GREEN}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def require(test, what):
    if not test:
        raise ValueError(what)


def check(x, expected, atol=0.0, rtol=0.0):
    np.testing.assert_allclose(x, expected, atol=atol, rtol=rtol, equal_nan=False)


def tex_rows(name):
    text = (MS / "tables" / (name + ".tex")).read_text()
    return [[c.strip() for c in line.rstrip("\\ ").split("&")]
            for line in text.splitlines() if "&" in line]


def tex_number(value):
    value = value.strip("$").replace(r"\times10^{", "e").replace("}", "")
    return float(value)


def figure(name, script, lines, paths, **items):
    return dict(figure=name, script=script,
                source_lines=lines, inputs=[str(p.relative_to(ROOT)) for p in paths], **items)


def guide(slope, xs, ls):
    return dict(slope=slope, rho=xs, error=slope * xs, linestyle=ls)


def scatter_series(points, toc=False):
    """Make parallel arrays in the order of plot calls, preserving coincident points."""
    groups = {}
    for pt in points:
        s, q, mz = pt["system"], pt["quantity"], pt["M_z"]
        if toc:
            if pt["rho"] <= 0 or pt["error"] <= 0:
                continue
        elif s == "C8H10" and mz in (64, 512):
            continue
        key = (s, q, mz)
        if key not in groups:
            groups[key] = dict(system=s, quantity=q, M=pt["M"], M_z=mz, metric=pt["metric"],
                               error_unit=NAC if q == "S0/S1 NAC" else GRAD, color=COLORS[s],
                               marker="o" if toc else {"S0 gradient": "o", "S1 gradient": "s", "S0/S1 NAC": "^"}[q],
                               filled=toc or key != ("C16H18", "S0 gradient", 512),
                               source=pt["source"], iteration=[], rho=[], error=[])
        for k in ("iteration", "rho", "error"):
            groups[key][k].append(pt[k])
    return list(groups.values())


def calibration():
    # make_figures_v7.py 39-107. Calibration and the TOC share the underlying 78 rows.
    points, histories = [], {}

    def add(s, q, m, mz, it, rho, error, metric, src):
        points.append(dict(system=s, quantity=q, M=m, M_z=mz, iteration=it, rho=rho,
                           error=error, metric=metric, source=str(src.relative_to(RUNS.parent))))

    def iterations(path, s, q, m, mz, metric):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        histories[s, q, mz] = [(r["iteration"], r["checked_true_residual_relative"])
                               for r in rows if r.get("checked_true_residual_relative") is not None]
        for r in rows:
            c = r.get("comparison_to_target")
            if c:
                add(s, q, m, mz, r["iteration"], r["checked_true_residual_relative"],
                    c["L2_error" if q == "S0/S1 NAC" else "max_abs_error"], metric, path)

    for tag, q, metric in (("grad", "S0 gradient", "max|g-g_FCI| (Eh/a0)"),
                           ("nac", "S0/S1 NAC", "||d-d_FCI||_2 (1/a0)")):
        for mz in (64, 128, 256, 512):
            iterations(RUNS / f"C8_ladder/{tag}_M{mz}/iterations.jsonl", "C8H10", q, 128, mz, metric)
    for mz, sub in ((1024, "C16_Mz/Mz1024"), (512, "prod_20261211/C16_S0_Mz512")):
        iterations(RUNS / sub / "iterations.jsonl", "C16H18", "S0 gradient", 256, mz,
                   "max|g-g_tight| (Eh/a0), g_tight at rho=2.35e-9")
    path = RUNS / "compare/C20_S0_BLA_COMPARISON.csv"
    for r in read_csv(path):
        add("C20H22", "S0 gradient", 256, 2048, r["label"].split("_")[-1], float(r["r_recomputed"]),
            abs(float(r["bla_analytic_minus_FD"])), "|g.q_BLA - R_f| (Eh/a0)", path)
    # Panel b uses nine literal values, including continuation iterations 5 to 8.
    histories["C20H22", "S0 gradient", 2048] = list(enumerate(
        [1., 4.15e-4, 6.38e-6, 4.09e-7, 1.31e-7, 9.9e-8, 8.2e-8, 6.8e-8, 4.59e-8]))
    path = RUNS / "compare/C16_S1_FD_COMPARISON.csv"
    for r in read_csv(path):
        add("C16H18", "S1 gradient", 256, 3072, r["label"].split("_")[-1], float(r["r_recomputed"]),
            float(r["max_abs_directional_error"]), "max_q |g.q - R_f| (Eh/a0)", path)

    archived = read_csv(CAL / "calibration_points.csv")
    require([{k: str(v) for k, v in p.items()} for p in points] == archived, "calibration_points.csv")
    for pt in archived:  # Retain ev*/it* labels in the two comparison series.
        for k in ("M", "M_z", "iteration"):
            if pt[k].isdigit():
                pt[k] = int(pt[k])
        for k in ("rho", "error"):
            pt[k] = float(pt[k])
    floors = {"C8H10": {"S0 gradient": 1e-9, "S0/S1 NAC": 5e-8},
              "C16H18": {"S0 gradient": 2e-8, "S1 gradient": 6e-8}, "C20H22": {"S0 gradient": 1e-8}}
    ratios = [p["error"] / p["rho"] for p in points if p["rho"] < 0.5 and
              p["error"] > 3 * floors[p["system"]][p["quantity"]]]
    stats = dict(n_points=len(points), n_above_floor=len(ratios), c_min=min(ratios),
                 c_median=np.median(ratios), c_max=max(ratios))
    summary = read_json(CAL / "calibration_summary.json")
    for k in stats:
        check(stats[k], summary[k])
    stats.update(floors_in_error_units=floors, criterion="rho < 0.5 and error > 3 * floor", c="error / rho")

    # make_figures_v7.py 109-172
    rr = np.logspace(-12, 0, 50)
    a = dict(axes="log-log", rho_limits=[1e-12, 2], error_limits=[1e-10, 5e-2],
             series=scatter_series(points), reference_lines=[guide(1e-3, rr, ":"), guide(5e-2, rr, "--")])
    b = dict(axes="linear-log", iteration_limits=[-0.5, 24], rho_limits=[1e-12, 2],
             production_band_rho=[1e-6, 1e-5], series=[])
    for s, m, mz, ls, mk in (("C8H10", 128, 64, ":", "x"), ("C8H10", 128, 128, "--", "s"),
                             ("C8H10", 128, 256, "-", "o"), ("C16H18", 256, 512, "-", "o"),
                             ("C16H18", 256, 1024, "-", "D"), ("C20H22", 256, 2048, "-.", "v")):
        it, rho = zip(*histories[s, "S0 gradient", mz][:20])
        b["series"].append(dict(system=s, quantity="S0 gradient", M=m, M_z=mz, M_z_over_M=mz/m,
                                iteration=it, rho=rho, linestyle=ls, marker=mk, color=COLORS[s],
                                open_marker=mk in "sDv"))
    sources = list(dict.fromkeys(RUNS.parent / p["source"] for p in points))
    return figure("calibration", "make_figures_v7.py", "39-172", sources,
                  rho_unit="dimensionless", panels=dict(a=a, b=b), statistics_all_rows_not_plotted=stats), archived


def ladder():
    # build_v7_assets.py 59-106
    csv1 = P12 / "P1a_C12/P1A_LADDER.csv"
    csv2 = P12 / "figures/fig_p1b_spectra_data.csv"
    cells = {(r["quantity"], int(r["M"]), int(r["Mz"])): r
             for r in read_csv(csv1) if float(r["tol"]) == 1e-8}
    panels = {}
    for panel, q in zip("abc", QUANTITIES):
        is_nac = q == "nac_01"
        field = "err_L2" if is_nac else "err_max_abs"
        series = []
        for m, mk, col in [(32, "o", BLUE), (64, "s", ORANGE), (128, "^", GREEN), (256, "D", INK)]:
            mz = sorted(k[2] for k in cells if k[:2] == (q, m))
            rows = [cells[q, m, z] for z in mz]
            series.append(dict(M=m, M_z=mz, M_z_over_M=[z/m for z in mz], error=[float(r[field]) for r in rows],
                               final_rho=[float(r["final_r"]) for r in rows], stop_reason=[r["stop_reason"] for r in rows],
                               color=col, marker=mk, open_marker=m in (64, 256)))
        panels[panel] = dict(system="C12H14", quantity=q, target="FCI", error_metric=field,
                             error_unit=NAC if is_nac else GRAD, response_tolerance=1e-8,
                             axes="log2-log10", M_z_over_M_ticks=[0.5, 1, 2, 4], series=series)
    ks = {}
    for r in read_csv(csv2):
        if r["system"] == "C16 (M = 256)" and r["k_for_eps_1e-8"]:
            ks.setdefault(r["series"], {})[int(r["bond"])] = int(float(r["k_for_eps_1e-8"]))
    series = []
    for name, label, mz, col in [
        ("state_S0", r"state $\Psi_0$", None, INK),
        ("response_grad_s0", "$z$, S$_0$ gradient ($M_z$=3072)", 3072, BLUE),
        ("response_grad_s1", "$z$, S$_1$ gradient ($M_z$=3072)", 3072, ORANGE),
        ("response_nac_01", "$z$, S$_0$/S$_1$ NAC ($M_z$=4096)", 4096, GREEN)]:
        d = ks[label]
        bonds = sorted(d)
        series.append(dict(quantity=name, source_series=label, M_z=mz, bond_1based=[b+1 for b in bonds],
                           multiplet_count=[d[b] for b in bonds], color=col, linestyle="--" if mz == 4096 else "-"))
    panels["d"] = dict(system="C16H18", M=256, discarded_weight_threshold=1e-8, axes="linear-log", series=series)
    require(len(cells) == 48, "C12 ladder")
    check([s["multiplet_count"][s["bond_1based"].index(8)] for s in series], [41, 192, 1022, 191])
    return figure("ladder", "build_v7_assets.py", "59-106", [csv1, csv2], panels=panels)


def reference(n):
    with np.load(REF[n], allow_pickle=False) as f:
        atoms = f["atoms"].astype(str).tolist()
        x, e = f["coords_bohr"], f["e_states"]
    require(atoms == ["C"] * n + ["H"] * (n+2) and x.shape == (2*n+2, 3), str(REF[n]))
    check(np.linalg.norm(np.diff(x[:n], axis=0), axis=1) * ANG, [1.34, 1.46] * (n//2-1) + [1.34], 1e-8)
    check(e, read_json(AN / "derived_numbers.json")["gaps"][f"C{n}"]["E"])
    return atoms, x, e


def vector(path, ref):
    atoms, x, _ = ref
    with np.load(path, allow_pickle=False) as f:
        check(f["coords_bohr"], x)
        if "atoms" in f:
            require(f["atoms"].tolist() == atoms, str(path))
        v = f["value"]
    require(v.shape == x.shape and np.all(np.isfinite(v)), str(path))
    return v


def direction(x, bonds):
    # make_figures.py 69-85. Signed displacements along the C-C axes, unit Cartesian norm.
    q = np.zeros_like(x)
    for i, sign in bonds:
        u = x[i+1] - x[i]
        u /= np.linalg.norm(u)
        q[i] -= sign * u
        q[i+1] += sign * u
    q -= q.mean(axis=0)
    return q / np.linalg.norm(q)


def bla(x, n):
    return direction(x, [(i, (-1)**i) for i in range(n-1)])


def c16_differences():
    # make_figures.py 45-67, 99-109. Use the first e_states in dictionary traversal order.
    def first_states(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "e_states":
                    yield v
                yield from first_states(v)

    energies, fd = {}, {}
    sources = [N16 / "ENDPOINT_LEDGER.json", MS / "tables/c16_nac_steps.tex"]
    for r in read_json(sources[0])["attempts"]:
        if not r["qualified"]:
            continue
        p = N16 / "endpoints" / Path(r["path"]).name / "result.json"
        raw = p.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == r["result_sha256"], str(p))
        key = (r["direction"], r["h_Bohr"], r["tight"], r["sign"])
        energies[key] = np.array(next(first_states(json.loads(raw))))
        sources.append(p)
    require(len(energies) == 24, "endpoint ledger")
    for dn in DIRECTIONS:
        for h, tight in [(h, False) for h in STEPS] + [(STEPS[-1], True)]:
            diff = (energies[dn, h, tight, 1] - energies[dn, h, tight, -1]) / (2*h)
            for i in (0, 1):
                fd[QUANTITIES[i], dn, h, tight] = diff[i]
    keymap = {"BLA": "bla", "Central C--C": "central_cc", "Adjacent C=C": "single_cc"}
    for line in sources[1].read_text().strip().splitlines():
        name, h, label, value, *_ = [c.strip() for c in line.rstrip("\\ ").split("&")]
        fd["nac_01", keymap[name], float(h), label == "Tighter"] = float(value)
    return fd, sources


def c16_fd(x, vectors):
    # make_figures.py 81-92, 111-151. The table-only V5NAC override never changes the artists.
    fd, paths = c16_differences()
    dirs = dict(bla=bla(x, 16), central_cc=direction(x, [(7, 1)]), single_cc=direction(x, [(8, 1)]))
    stored = read_json(AN / "derived_numbers.json")["fd_summary"]
    dc = read_json(PREC / "result.json")["directional_comparisons"]
    panels = []
    for row, q in enumerate(QUANTITIES):
        unit, scale = (NAC, 1e-6) if q == "nac_01" else (GRAD, 1e-7)
        table = tex_rows(("c16_s0_steps", "c16_s1_steps", "c16_nac_steps")[row])
        for col, dn in enumerate(DIRECTIONS):
            a = (vectors[q] * dirs[dn]).sum()
            std = np.array([fd[q, dn, h, False] for h in STEPS])
            tight = fd[q, dn, 0.0005, True]
            rf, rc = (4 * std[2] - std[1])/3, (4 * std[1] - std[0])/3
            delta = tight - std[2]
            res = max(abs(rf-rc), abs(delta))
            bar = res/scale
            y = (a-rf)/scale
            check([*std, tight], [float(r[3]) for r in table[col*4:col*4+4]], 5.1e-13)
            ref = stored[f"{row}:{dn}"]
            check(a, ref["an"], 1e-15)
            if row == 1:
                check(a, dc[dn]["analytic_Eh_Bohr"], 1e-12)
            if row != 2:
                check([a-rf, rf-rc, delta], [ref[k] for k in ("diff", "fc", "ts")], 1e-15)
            panel = dict(row_1based=row+1, column_1based=col+1, quantity=q, direction=dn,
                         unit=unit, y_axis_unit_in_base_unit=scale, analytic=a,
                         standard=dict(h_bohr=STEPS, h2_in_1e_minus6_bohr2=np.square(STEPS)*1e6, D=std,
                                       analytic_minus_D=a-std, y=(a-std)/scale),
                         tighter=dict(h_bohr=[0.0005], h2_in_1e_minus6_bohr2=[0.25], D=[tight],
                                      analytic_minus_D=[a-tight], y=[(a-tight)/scale]),
                         richardson=dict(h2_in_1e_minus6_bohr2=[0], R_f=rf, R_c=rc, R_f_minus_R_c=rf-rc,
                                         tighter_minus_standard=delta, resolution=res, analytic_minus_R_f=a-rf,
                                         y=[y], yerr=[bar], error_bar_y_limits=[y-bar, y+bar]),
                         resolution_band_y=[-bar, bar], zero_line_y=0)
            if row == 2:
                panel["table_only"] = dict(analytic_minus_R_f=ref["diff"], abs_R_f_minus_R_c=abs(ref["fc"]),
                                           tighter_minus_standard=ref["ts"])
            panels.append(panel)
    return figure("c16_fd_convergence", "make_figures.py", "37-92, 99-151, 236-242",
                  [REF[16], *VECTORS.values(), *paths, AN / "derived_numbers.json"],
                  system="C16H18", directions=DIRECTIONS, direction_vectors_xyz_unit_norm=dirs,
                  y_definition="(analytic - FD) / y_axis_unit_in_base_unit. Error bars and bands use the same scale.",
                  panels=panels)


def c16_bonds(x, vectors):
    # make_figures.py 93-97, 153-194. These local stretches do not use the translation projection.
    idx = np.arange(1, 16)
    projections = {q: [] for q in QUANTITIES}
    for i in range(15):
        u = x[i+1] - x[i]
        u /= np.linalg.norm(u)
        stretch = np.zeros_like(x)
        stretch[i] -= u / np.sqrt(2)
        stretch[i+1] += u / np.sqrt(2)
        for q in projections:
            projections[q].append((vectors[q] * stretch).sum())
    saved = read_json(AN / "derived_numbers.json")["bond_projections"]
    for q, label in zip(QUANTITIES, ("g0", "g1", "nac")):
        check(projections[q], saved[label], 1e-15)
    c = x[:16] - x[:16].mean(0)
    angle = np.arctan2(*(c[-1, :2] - c[0, :2])[::-1])
    rot = np.array([[np.cos(-angle), -np.sin(-angle)], [np.sin(-angle), np.cos(-angle)]])
    p = c[:, :2] @ rot.T
    p = (p-p[0]) * (14 / (p[-1, 0]-p[0, 0])) + np.array([1., 0.])
    mid = (p[1:]+p[:-1])/2
    labels = mid.copy()
    labels[:, 1] += np.where(mid[:, 1] > p[:, 1].mean(), 0.28, -0.28)
    a = dict(unit="schematic plot coordinates", carbon_1based=np.arange(1, 17), carbon_xy=p,
             bond_1based=idx, bond_segments_xy=np.stack((p[:-1], p[1:]), axis=1),
             bond_types=["C=C" if b % 2 else "C-C" for b in idx], bond_number_label_xy=labels,
             q_cen=dict(bond_1based=8, label_xy=[mid[7, 0], p[:, 1].max()+0.75], color=ORANGE),
             q_adj=dict(bond_1based=9, label_xy=[mid[8, 0]+0.6, p[:, 1].min()-0.85], color=GREEN),
             x_limits=[0.3, 15.7], y_limits=[p[:, 1].min()-1.1, p[:, 1].max()+1.1])
    shared = dict(bond_1based=idx, x_limits=[0.3, 15.7], zero_line_y=0,
                  double_bond_shaded_x_ranges=[[b-.5, b+.5] for b in idx[::2]])
    b = dict(**shared, grad_s0_Eh_per_bohr=projections["grad_s0"], grad_s1_Eh_per_bohr=projections["grad_s1"])
    c = dict(**shared, d01_per_bohr=projections["nac_01"])
    return figure("c16_bond_resolved", "make_figures.py", "37-43, 93-97, 153-194",
                  [REF[16], *VECTORS.values()], system="C16H18", panels=dict(a=a, b=b, c=c))


def memory_wall(timings, c24):
    # build_v7_assets.py 183-211. Preserve insertion order and all repeated k values.
    ks = list(range(4, 31, 2))
    det = [comb(k, k//2)**2 for k in ks]
    csf = [comb(k+1, k//2)*comb(k+1, k//2+1)//(k+1) for k in ks]
    gib = lambda counts: [8*n/1024**3 for n in counts]
    dims = read_csv(CAL / "fci_dimensions.csv")
    require([(int(r["k"]), int(r["n_det"]), int(r["n_csf_singlet"])) for r in dims] ==
            list(zip(ks, det, csf)), "FCI dimensions")
    fci = dict(k=ks, determinant_count=det, singlet_CSF_count=csf, bytes_per_coefficient=8,
               determinant_vector_GiB=gib(det), singlet_CSF_vector_GiB=gib(csf))
    prod = [(8, 0.378, "grad_s0", 128, 128, "literal, line 193")]
    for i, r in enumerate(timings):
        if r["kind"] == "prod" and r.get("peak_rss_gib"):
            k = int(re.search(r"C(\d+)H", r["system"]).group(1))
            prod.append((k, r["peak_rss_gib"], r["quantity"], r["M"], r["Mz"], f"TIMINGS.json[{i}]"))
    for name, r in c24["cells"].items():
        prod.append((24, r["peak_rss_gib"], r["quantity"], 256, r["Mz"], "C24_SUMMARY.json cells/" + name))
    tight = [(16, 66.9, "grad_s1", 256, 3072, "literal, line 200"),
             (16, 119.6, "nac_01", 256, 4096, "literal, line 200"),
             (20, 52.9, "grad_s0", 256, 2048, "literal, line 200")]
    def scatter(rows, filled):
        return dict(filled=filled, **dict(zip(("k", "peak_rss_GiB", "quantity", "M", "M_z", "source"), zip(*rows))))
    check([round(r[1], 1) for r in prod[1:]], [float(r[8]) for r in tex_rows("v7_si_timings")])
    # Audit the four literal values separately. Keep the rounded values used by the plot.
    p8 = RUNS / "C8_ladder/grad_M128/iterations.jsonl"
    p16g = PREC / "result.json"
    p16n = N16 / "nac_history/result.json"
    p20 = MS / "C20/response_52790493/result.json"
    r8 = json.loads(p8.read_text().splitlines()[-1])
    g, d, g20 = map(read_json, [p16g, p16n, p20])
    observed = [
        (p8, r8["peak_rss_gib"], r8["checked_true_residual_relative"]),
        (p16g, g["peak_RSS_KiB"]/1024**2, g["certificate"]["true_residual_relative"]),
        (p16n, d["peak_RSS_KiB"]/1024**2, d["solver_progress"]["current_certificate"]["true_residual_relative"]),
        (p20, g20["timing"]["peak_rss_KiB"]/1024**2, g20["certificate"]["true_residual_relative"])]
    audit = []
    for (k, peak, q, m, mz, _), (path, actual, rho) in zip([prod[0]] + tight, observed):
        check(peak, round(actual, 3 if k == 8 else 1))
        audit.append(dict(k=k, quantity=q, M=m, M_z=mz, plotted_GiB=peak, observed_GiB=actual,
                          rho_in_source_record=rho, source=str(path.relative_to(ROOT))))
    return figure("memory_wall_v8", "build_v7_assets.py", "57-58, 183-211", [TIMINGS, C24],
                  literal_provenance_not_plotted=audit, axes="linear-log", k_limits=[3, 31], k_unit="active orbitals in CAS(k,k)",
                  FCI=fci, production=scatter(prod, True), tightly_converged=scatter(tight, False),
                  legend_as_drawn=dict(production_M_z_over_M=[2, 4], tight_rho_upper_bound=3e-8),
                  annotation=dict(label="CAS(20,20): 254 GiB", anchor_k_GiB=[20, gib(det)[ks.index(20)]],
                                  text_k_GiB=[21.3, 1.0]))


def si_fd(c20, c24, refs):
    # build_v7_assets.py 213-240. C20 uses the last saved derivative, even if the stop was earlier.
    panels = []
    for n, data, fd, names in [
        (20, c20, c20["fd"], ("grad_s0_Mz1024", "grad_s1_Mz1024", "nac_Mz1024")),
        (24, c24, c24, ("grad_s0_Mz1024", "grad_s1_Mz512", "nac_01_Mz512"))]:
        for j, (q, name) in enumerate(zip(QUANTITIES, names)):
            cell = data["cells"][name]
            a = cell["final" if n == 20 else "vs_fd"]["analytic"]
            unit = NAC if j == 2 else GRAD
            if n == 20:
                path = RUNS / "prod_20261211" / ("C20_" + ("S0", "S1", "NAC")[j] + "_Mz1024")
            else:
                path = P12 / "P2_C24" / name / "run"
            v = vector(path / "derivative.npz", refs[n])
            check((v * bla(refs[n][1], n)).sum(), a, 2e-14)
            p = dict(row_1based=1 if n == 20 else 2, column_1based=j+1, system=f"C{n}H{n+2}",
                     quantity=q, cell=name, M_z=cell["Mz"], analytic=a, unit=unit,
                     iteration=cell["iterates"][-1]["iteration"], y_axis_unit_in_base_unit=1e-6, zero_line_y=0)
            for tag, key in (("std", "standard"), ("tight", "tight")):
                points = []
                for k, c in fd["central"].items():
                    if k.startswith(tag):
                        d = c["nac_antisym_0d1"] if j == 2 else c["dE"][j]
                        sign = -1 if j == 2 and abs(a+d) < abs(a-d) else 1
                        points.append((c["h"], d, sign))
                h, raw, sign = map(np.array, zip(*sorted(points)))
                d = raw * sign
                check(h[:2], [0.0005, 0.001])
                rf = (4*d[0]-d[1])/3
                r = fd["richardson" if tag == "std" else "richardson_tight"]["0.0005/0.001"]
                check(rf, r["nac_antisym_0d1"] if j == 2 else r["dE"][j], 1e-15)
                p[key] = dict(h_bohr=h, h2_in_1e_minus6_bohr2=h**2 * 1e6, D_raw=raw, sign_applied=sign,
                              D=d, analytic_minus_D=a-d, y=(a-d)*1e6,
                              not_plotted=dict(R_f=rf, analytic_minus_R_f=a-rf))
            panels.append(p)
    return figure("si_fd_c20_c24", "build_v7_assets.py", "54, 58, 213-240", [C20, C24],
                  direction="BLA", y_definition="(analytic - D) * 1e6", panels=panels)


def application():
    # build_v7_assets.py 108-157. All energies in panel a share E0(0) within each system.
    configs = [("C16H18", "C16_traj_s1", 0.5), ("C16H18", "C16_traj_half", 0.25),
               ("C20H22", "C20_traj_s1_mz1024", 0.5)]
    panels = {key: {"series": []} for key in "abcdef"}
    panels["d"]["zero_line_angstrom"] = 0
    panels["e"]["unit"] = "1e-3 per atomic unit of time"
    paths = []
    summary = read_json(AN / "apps/APPS_SUMMARY.json")
    for s, name, dt in configs:
        p = AN / f"apps/traj_{name}.csv"
        paths.append(p)
        rows = read_csv(p)
        t = {k: np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows]) for k in rows[0]}
        ts = t["t_fs"]
        info = summary[name]
        check(np.diff(ts), np.full(len(ts)-1, dt))
        drift = t["e_tot"] - t["e_tot"][0]
        check([drift[-1], np.abs(drift).max()], [info["e_tot_drift_Eh"], info["e_tot_max_dev_Eh"]])
        base = dict(system=s, M_z=info["settings"]["mz"], dt_fs=dt, time_fs=ts)
        panels["f"]["series"].append(dict(**base, E_tot_initial_Eh=t["e_tot"][0],
                                          delta_E_tot_mEh=drift*1e3, linestyle=":" if dt == 0.25 else "-"))
        if dt == 0.25:
            continue
        e0 = t["E0"][0]
        curves = {f"E_S{i}_minus_E_S0_initial_eV": (t[f"E{i}"]-e0)*EV for i in range(3)}
        panels["a"]["series"].append(dict(**base, E_S0_initial_Eh=e0, **curves,
                                          linestyle="-" if s == "C16H18" else "--"))
        panels["b"]["series"].append(dict(**base, S1_minus_S0_eV=t["gap_eV"]))
        panels["c"]["series"].append(dict(**base, d01_norm_per_bohr=t["nac_norm"]))
        panels["d"]["series"].append(dict(**base, central_BLA_angstrom=t["central_bla_A"]))
        ok = np.isfinite(t["tdc_overlap_01"])
        analytic, overlap = t["tdc_analytic_mid_01"][ok], t["tdc_overlap_01"][ok]
        panels["e"]["series"].append(dict(system=s, dt_fs=dt, time_midpoint_fs=ts[ok]-0.25,
                                          analytic_v_dot_d01=analytic*1e3, overlap_01=overlap*1e3))
        check([ts[t["gap_eV"].argmin()], t["gap_eV"].min(), t["central_bla_A"].min(), t["nac_norm"].max()],
              [info["gap_eV_at_min_t"], info["gap_eV_min"], info["central_bla_A"]["min"], info["nac_norm"]["max"]])
        check(np.sqrt(np.mean((analytic-overlap)**2))/np.sqrt(np.mean(analytic**2)), info["tdc"]["rel_rms"], 1e-15)
    return figure("application", "build_v7_assets.py", "21, 108-157", paths, active_state="S1", eV_per_Eh=EV,
                  panels=panels)


def toc(archived, ref):
    # build_v7_assets.py 242-269. Use all positive rows, including overlapping C8 points.
    left = dict(axes="log-log", series=scatter_series(archived, toc=True),
                reference_line=guide(5e-2, np.logspace(-9, 0, 10), "-"), marker_alpha=0.8)
    path = RUNS / "prod_20261211/C20_NAC_Mz1024/derivative.npz"
    atoms, x, _ = ref
    x = x * ANG
    nac = vector(path, ref)
    p = x - x.mean(0)
    _, u = np.linalg.eigh(p.T @ p)
    basis = u[:, ::-1][:, :2]
    # Eigenvector signs are arbitrary. Orient both axes as in the archived drawing.
    basis = basis * np.sign((p[0] - p[1]) @ basis)
    xy, v = p @ basis, nac @ basis
    c = np.array([i for i, a in enumerate(atoms) if a == "C"])
    pairs = np.array([(i, j) for i in range(len(x)) for j in range(i+1, len(x))
                      if np.linalg.norm(x[i]-x[j]) < (1.6 if atoms[i] == atoms[j] == "C" else 1.15)])
    require(len(pairs) == 41 and len(c) == 20, "TOC geometry")
    # Sign check against the first bond of the archived TOC: C1 lies to the upper right of C2.
    require(np.all(xy[0] > xy[1]), "PCA sign differs from archived toc.pdf")
    right = dict(system="C20H22", M_z=1024, aspect="equal", elements=atoms,
                 xyz_angstrom=x, d01_xyz_per_bohr=nac, origin_angstrom=x.mean(0), basis_xyz_by_xy=basis,
                 xy_angstrom=xy, d01_xy_per_bohr=v, bond_cutoffs_angstrom=dict(CC=1.6, other=1.15),
                 bond_atom_pairs_1based=pairs+1, bond_segments_xy_angstrom=xy[pairs],
                 carbon_scatter_xy_angstrom=xy[c],
                 quiver=dict(atom_index_1based=c+1, x_angstrom=xy[c, 0], y_angstrom=xy[c, 1],
                             u_per_bohr=v[c, 0], v_per_bohr=v[c, 1], scale=1.6, width=0.012, angles="uv"))
    return figure("toc", "build_v7_assets.py", "21, 242-269",
                  [CAL / "calibration_points.csv", REF[20], path], panels=dict(left=left, right=right))


def geom_files(refs, vectors):
    """Keep the original orientation and atom order. No normalization, mass weighting or phase flip."""
    out = {}
    for n, (atoms, x, e) in refs.items():
        system = f"C{n}H{n+2}"
        comment = f"{system} benchmark (Franck-Condon) | angstrom | archive order"
        if n == 16:
            comment += " | CSV: +grad S1 (Eh/bohr), d01 (bohr^-1, archived phase, d01.BLA > 0)"
        lines = [str(len(atoms)), comment]
        for a, xyz in zip(atoms, x*ANG):
            lines.append(a + "  " + "  ".join(f"{v:.15f}" for v in xyz))
        out[f"geom/{system}_FC.xyz"] = "\n".join(lines) + "\n"
        if n in (16, 20):
            rows = tex_rows("c16_geometry" if n == 16 else "v7_c20_geometry")
            require([r[0][0] for r in rows] == atoms, f"{system} geometry order")
            check(x*ANG, np.array([r[1:] for r in rows], float), 5.01e-7)
        else:
            check(e, read_json(C24)["reference_e_states"])

    # build_v7_assets.py 167-181. Input XYZ already in angstrom. Principal-axis order for checks only.
    atoms, x, _ = refs[16]
    numbers = read_json(AN / "minima.json")
    for k, name in enumerate(("S0MIN", "S1MIN")):
        lines = (OPT / f"{name}.xyz").read_text().splitlines()
        rows = [s.split() for s in lines[2:] if s.strip()]
        require(int(lines[0]) == len(atoms) and [r[0] for r in rows] == atoms, name)
        require(numbers["minima"][name]["converged"] and "converged=True" in lines[1], name)
        xyz = np.array([r[1:4] for r in rows[:16]], float)
        p = xyz - xyz.mean(0)
        u = np.linalg.eigh(p.T @ p)[1][:, -1]
        order = np.argsort(p @ u)
        lengths = np.linalg.norm(np.diff(xyz[order], axis=0), axis=1)
        check(lengths, numbers["minima_bonds"][name], 1e-13)
        check(lengths, [float(r[2+k]) for r in tex_rows("v7_minima")], 5.01e-5)
        lines[1] = "C16H18 | angstrom | " + lines[1]
        out[f"geom/C16H18_S{k}_min.xyz"] = "\n".join(lines) + "\n"

    rows = tex_rows("c16_arrays")
    labels = [a + str(atoms[:i+1].count(a)) for i, a in enumerate(atoms)]
    require(labels == [r[0] for r in rows], "C16 SI labels")
    array = np.array([r[1:] for r in rows], float)
    check(vectors["grad_s0"], array[:, :3], 5.01e-9)
    for q, name, key, unit, cols, tol in [
        ("grad_s1", "S1_gradient", "grad_S1", "Eh_per_bohr", slice(3, 6), 5.01e-9),
        ("nac_01", "S0_S1_NAC", "d01", "per_bohr", slice(6, 9), 5.01e-8)]:
        v = vectors[q]
        check(v, array[:, cols], tol)
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["atom_index_1based", "element", "label", "x_angstrom", "y_angstrom", "z_angstrom"] +
                   [f"{key}_{axis}_{unit}" for axis in "xyz"])
        for i, (a, label, xyz, components) in enumerate(zip(atoms, labels, x*ANG, v), 1):
            w.writerow([i, a, label] + [f"{coord:.15f}" for coord in xyz] + [f"{c:.17g}" for c in components])
        out[f"geom/C16H18_FC_{name}.csv"] = buf.getvalue()
    return out



def verify_tables(figures):
    """Check the printed precision of the table rows used to interpret the plots."""
    by_name = {f["figure"]: f for f in figures}
    fd = by_name["c16_fd_convergence"]["panels"]
    for p, row in zip(fd, tex_rows("c16_directional")):
        check(p["analytic"], float(row[2]), 5.01e-10)
        # The NAC table uses the archived high-precision summary instead of plotted D(h).
        r = p["richardson"]
        v = p.get("table_only", r)
        triplet = [v["analytic_minus_R_f"], v.get("abs_R_f_minus_R_c", abs(r["R_f_minus_R_c"])),
                   v["tighter_minus_standard"]]
        check([float(f"{x:.3e}") for x in triplet], [tex_number(x) for x in row[3:]])
    panels = by_name["ladder"]["panels"]
    for row in tex_rows("v7_si_c12_ladder"):
        m, mz = map(int, row[:2])
        for i, panel in enumerate("abc"):
            s = next(s for s in panels[panel]["series"] if s["M"] == m)
            j = s["M_z"].index(mz)
            check([float(f"{s[key][j]:.1e}") for key in ("error", "final_rho")],
                  [tex_number(x) for x in row[2+2*i:4+2*i]])
    for s, row in zip(panels["d"]["series"], tex_rows("v7_si_spectra")[-4:]):
        k = s["multiplet_count"]
        check([max(k), s["bond_1based"][k.index(max(k))]], list(map(int, row[-2:])))
    large = by_name["si_fd_c20_c24"]["panels"]
    row0 = None
    for row in tex_rows("v7_si_c20_c24_fd"):
        if row[0].startswith(r"\textit"):
            row0 = 0 if "20" in row[0] else 3
        elif row[0].startswith("0."):
            for j, p in enumerate(large[row0:row0+3]):
                s = p[row[1]]
                i = list(s["h_bohr"]).index(float(row[0]))
                check(s["D_raw"][i], float(row[2+j]), 5.01e-10)
    for i, p in enumerate(large[3:]):
        row = tex_rows("v7_fd_c24")[i]
        check(p["analytic"], float(row[2]), 5.01e-10)
        delta = p["tight" if i == 2 else "standard"]["not_plotted"]["analytic_minus_R_f"]
        check(float(f"{delta:.1e}"), tex_number(row[3]))
    app = by_name["application"]["panels"]
    for s, row in zip(app["f"]["series"], tex_rows("v7_si_traj")):
        drift = s["delta_E_tot_mEh"]
        check([s["time_fs"][-1], drift[-1], abs(drift).max()], list(map(float, row[2:5])), 0.005)
    for s, row in zip(app["b"]["series"], tex_rows("v7_si_traj")[::2]):
        gap = s["S1_minus_S0_eV"]
        check([gap.min(), s["time_fs"][gap.argmin()]], [float(x.strip("()")) for x in row[5].split()], 0.005)


def numpy_json(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v).__name__)


def build():
    refs = {n: reference(n) for n in REF}
    vectors = {q: vector(p, refs[16]) for q, p in VECTORS.items()}
    x = refs[16][1]
    cal, archived = calibration()
    c24 = read_json(C24)
    figures = [cal, ladder(), c16_fd(x, vectors), c16_bonds(x, vectors),
               memory_wall(read_json(TIMINGS), c24), si_fd(read_json(C20), c24, refs),
               application(), toc(archived, refs[20])]
    verify_tables(figures)
    files = {f["figure"] + ".json": json.dumps(f, indent=2, ensure_ascii=False, allow_nan=False,
                                               default=numpy_json) + "\n" for f in figures}
    files.update(geom_files(refs, vectors))
    return {name: text.encode("utf-8") for name, text in files.items()}


def compare_json(old, new, key):
    """Allow only roundoff in floating point results across BLAS implementations."""
    if isinstance(old, dict):
        require(old.keys() == new.keys(), key)
        for name in old:
            compare_json(old[name], new[name], key + "/" + name)
    elif isinstance(old, list):
        require(len(old) == len(new), key)
        for i, (a, b) in enumerate(zip(old, new)):
            compare_json(a, b, f"{key}/{i}")
    elif isinstance(old, float):
        require(np.isclose(old, new, rtol=2e-13, atol=2e-15), key)
    else:
        require(old == new, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate all 15 files without writing")
    parser.add_argument("--out", type=Path, default=OUT, help="destination, defaults to figdata")
    args = parser.parse_args()
    files = build()
    dest = args.out
    require(not dest.is_symlink() and not (dest / "geom").is_symlink(), "output directory")
    missing = []
    for name, data in files.items():
        p = dest / name
        require(not p.is_symlink(), f"Refusing symlink {p}")
        if not p.exists():
            missing.append(name)
        elif p.read_bytes() != data:
            require(name.endswith(".json"), f"File differs {p}")
            compare_json(read_json(p), json.loads(data), name)
    if args.check:
        require(not missing, f"Missing files {missing}")
    elif missing:
        (dest / "geom").mkdir(exist_ok=True, parents=True)
        for name in missing:
            with (dest / name).open("xb") as f:
                f.write(files[name])
    print(f"{len(files)} files checked, {len(missing)} created, none overwritten")


if __name__ == "__main__":
    main()
