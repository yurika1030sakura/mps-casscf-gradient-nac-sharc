#!/usr/bin/env python3
"""Recalculate the numerical tables and check the distributed figure data offline."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from math import comb

import numpy as np
import fdlib

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data")
RUNS = DATA / "runs"
BENCH = RUNS / "fci_benchmark_20261211/C12_sto3g"
P = RUNS / "p1p2_20261211"
C = DATA / "controls"
APP = RUNS / "app_v2_sa3"
OUT = Path("build")
Q = ("grad_s0", "grad_s1", "nac_01")
TAGS = ("S0", "S1", "NAC")
DIRS = ("bla", "central_cc", "single_cc")
ANG = 0.529177210903
EV = 27.211386245988


def read(path):
    return json.loads(Path(path).read_text())


def array(path, key="value"):
    with np.load(path, allow_pickle=False) as z:
        return z[key]


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(script, *args):
    cmd = [sys.executable, "-B", script, *map(str, args)]
    res = subprocess.run(cmd, text=True, stdout=subprocess.PIPE)
    if res.returncode:
        print(res.stdout, file=sys.stderr)
        res.check_returncode()
    print(script, "OK")


def compare_csv(new, old):
    def table(p):
        with p.open(newline="") as f:
            return list(csv.DictReader(f))

    a, b = table(new), table(old)
    if not a or len(a) != len(b):
        raise ValueError(f"Unexpected row count in {new}")
    for i, (r, s) in enumerate(zip(a, b)):
        for k in r:
            if r[k] != s[k]:
                np.testing.assert_allclose(
                    float(r[k]),
                    float(s[k]),
                    rtol=1e-10,
                    atol=2e-15,
                    err_msg=f"{new} row {i + 1}, {k}",
                )


def collect():
    run("src/materialize.py")
    for path, source in read("drivers/sources.json").items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Source mismatch in {path}")
    run("analysis/collect_p1a.py", "--spec", "analysis/C12.json", "--out", OUT / "C12")
    run("analysis/collect_p2.py", "--spec", "analysis/C24.json")
    run("analysis/c8_ladder.py", OUT / "C8", *sorted((RUNS / "C8_ladder").glob("*_M*")))
    for mode, sub in [("c20_s0", "C20_S0_assemble"), ("c16_s1", "C16_S1_assemble")]:
        run("analysis/compare_fd.py", "--mode", mode, "--out", OUT / mode, RUNS / sub)
    for script in (
        "collect_apps",
        "collect_timings",
        "compare_c16_prod",
        "compare_c20_nac_fd",
    ):
        run(f"analysis/{script}.py")
    for sub, base in [
        ("C12", P / "P1a_C12"),
        ("C24", P / "P2_C24"),
        ("apps", DATA / "summary/apps"),
        ("c16_prod", DATA / "summary/c16_prod"),
        ("timings", DATA / "summary/timings"),
        ("c20_nacfd", DATA / "summary/c20_nacfd"),
    ]:
        for f in base.glob("*.csv"):
            compare_csv(OUT / sub / f.name, f)
    finite_m = [
        row
        for case in read(OUT / "C12/P1A_FD.json")
        for row in case["analytic_vs_finite_M_FD"]
        if row["Mz"] == 4 * row["M"]
    ]
    write("C12_finite_M", finite_m)
    run("figdata/export_figdata.py", "--check")


def metric(value, exact, k):
    diff = fdlib.compare(value, exact, Q[k])
    return diff["L2_error" if k == 2 else "max_abs_error"]


def fci_table():
    rows, precision = [], []

    def add(name, k, v, target, rho):
        rows.append(
            dict(system=name, quantity=Q[k], error=metric(v, target, k), rho=rho)
        )

    for geom, job in [("original", "52813142"), ("displaced", "52813142")]:
        for job_id in ("52794534", "52803993", "52813142"):
            base = C / "C4" / job_id / geom
            grad = base / "gradient/derivative.npz"
            error = metric(array(grad), array(base / "fci/exact_arrays.npz", "grad"), 0)
            rho = read(grad.with_name("result.json"))["certificate"][
                "true_residual_relative"
            ]
            precision.append(
                dict(
                    geometry=geom,
                    run=job_id,
                    settings="initial" if job_id == "52794534" else "tighter",
                    rho=rho,
                    error=error,
                )
            )
        for k in [0, 1, 2] if geom == "original" else [0, 2]:
            base = C / "C4" / job / geom
            if k == 1:
                f = C / "C4/S1/S1_gradient.npz"
                exact = array(f, "exact")
            else:
                f = base / ("gradient" if k == 0 else "nac") / "derivative.npz"
                exact = array(
                    base / "fci/exact_arrays.npz", "grad" if k == 0 else "nac"
                )
            add(
                "C4 " + geom,
                k,
                array(f),
                exact,
                read(f.with_name("result.json"))["certificate"][
                    "true_residual_relative"
                ],
            )
    for k, field in [(0, "gradient"), (2, "nac")]:
        f = C / "C8" / (field + ".npz")
        add(
            "C8",
            k,
            array(f),
            array(C / "C8/fci.npz", "grad" if k == 0 else "nac"),
            read(f.with_suffix(".json"))["certificate"]["true_residual_relative"],
        )
    for k, name in enumerate(("s0", "s1", "nac")):
        folder = BENCH / ("dmrg_" + name)
        add(
            "C12",
            k,
            array(folder / "derivative.npz"),
            array(BENCH / "fci" / (Q[k] + ".npz")),
            read(folder / "result.json")["final_true_residual_relative"],
        )
    np.testing.assert_allclose(
        [r["error"] for r in rows],
        [
            1.17e-9,
            2.27e-9,
            1.78e-8,
            2.10e-9,
            3.85e-8,
            5.33e-10,
            4.15e-8,
            5.15e-9,
            4.94e-9,
            1.48e-7,
        ],
        rtol=0.004,
    )
    write("table1_fci", rows)
    write("reference_precision", precision)
    for name in ("HeH_plus", "H4"):
        base = C / name
        d = read(base / "result.json")["result"]
        for k, key, field in [(0, "gradients", "grad"), (2, "nacs", "nac")]:
            slot = next(iter(d[key].values()))
            cert = slot.get("certificate") or next(
                iter(d["diagnostics"][field].values())
            )
            add(
                name,
                k,
                np.array(slot[field]),
                array(base / "exact_reference.npz", field),
                cert["true_residual_relative"],
            )
    write("si_fci", rows)
    return {r["quantity"]: r["error"] for r in rows if r["system"] == "C12"}


def systems():
    rows = []
    for n in [4, 8, 12, 16, 20, 24, 30]:
        with np.load(f"inputs/C{n}/reference.npz") as z:
            energies = z["e_states"]
            nc = int(z["ncore"])
            nv = len(z["mo"]) - nc - n
            rows.append(
                dict(
                    n=n,
                    determinants=comb(n, n // 2) ** 2,
                    orbital_rotations=nc * n + (nc + n) * nv,
                    gap10_eV=(energies[1] - energies[0]) * EV,
                    gap20_eV=(energies[2] - energies[0]) * EV,
                )
            )
    write("systems", rows)


def endpoint_stencils():
    """Build signed central differences from energies and aligned overlaps."""
    groups = [
        ("C16", 16, [DATA / "C16/endpoints"], 24),
        ("C20_energy", 20, [DATA / "C20/energy_fd"], 8),
        ("C20", 20, [P / "P2_C20_nacfd/fd", DATA / "summary/c20_nacfd/fd_extra"], 10),
        ("C24", 24, [P / "P2_C24/fd"], 8),
    ]
    groups.extend((f"C12_M{m}", 12, [P / f"P1a_C12/M{m}/fd"], 8) for m in (32, 64))
    diff, rows, overlaps = {}, [], []
    for label, n, folders, expected in groups:
        paths = sorted(
            f.parent for folder in folders for f in folder.glob("*/result.json")
        )
        if len(paths) != expected:
            raise ValueError(f"Missing endpoints for {label}")
        points = {}
        x = array(f"inputs/C{n}/reference.npz", "coords_bohr")
        for path in paths:
            rec = read(path / "result.json")
            h, sign, direction = rec["h_Bohr"], rec["sign"], rec["direction"]
            tight = rec.get("tightened", False) or "_tight_" in path.name
            q = array(f"inputs/C{n}/directions.npz", direction)
            np.testing.assert_allclose(np.linalg.norm(q), 1, atol=1e-14, rtol=0)
            with np.load(path / "point.npz") as z:
                np.testing.assert_allclose(
                    x + sign * h * q, z["coords_bohr"], rtol=0, atol=1e-12
                )
                np.testing.assert_allclose(
                    z["e_states"], rec["e_states"], rtol=0, atol=1e-11
                )
            O = fdlib.aligned_overlap(
                dict(
                    O=np.array(rec["raw_state_overlaps"]), perm=rec["state_permutation"]
                )
            )
            if not np.all(np.diag(O) > 0):
                raise ValueError(f"Root assignment failed at {path}")
            overlaps.append(
                dict(
                    series=label,
                    direction=direction,
                    h=h,
                    tight=tight,
                    sign=sign,
                    O01=O[0, 1],
                    O10=O[1, 0],
                    symmetric_sum=O[0, 1] + O[1, 0],
                )
            )
            points.setdefault((direction, h, tight), {})[sign] = np.r_[
                rec["e_states"], O[0, 1], O[1, 0]
            ]
        for (direction, h, tight), pair in sorted(points.items()):
            e0, e1, e2, d01, d10 = (pair[1] - pair[-1]) / (2 * h)
            nac = d01 if n == 16 else (d01 - d10) / 2
            rows.append(
                dict(
                    series=label,
                    direction=direction,
                    h=h,
                    tight=tight,
                    dE0=e0,
                    dE1=e1,
                    dE2=e2,
                    D01=d01,
                    D10=d10,
                    antisymmetry_defect=d01 + d10,
                    nac=nac,
                )
            )
            diff[label, direction, h, tight] = np.array([e0, e1, nac])
    write("central_differences", rows)
    write("overlaps", overlaps)
    return diff


def projections(diff):
    rows = []
    errors = {}

    def add(n, k, mz, step, path, role):
        v = array(path)
        for direction in DIRS if n == 16 else DIRS[:1]:
            label = "C20_energy" if n == 20 and k < 2 else f"C{n}"
            value = np.sum(v * array(f"inputs/C{n}/directions.npz", direction))
            use_tight = k == 2 and n >= 20

            def D(h, tight=use_tight):
                return diff[label, direction, h, tight][k]

            def R(tight):
                return (4 * D(0.0005, tight) - D(0.001, tight)) / 3

            rf = R(use_tight)
            dc = abs(rf - (4 * D(0.001) - D(0.002)) / 3) if n != 24 else None
            shift = D(0.0005, True) - D(0.0005, False)
            change = R(False) - R(True) if use_tight else None
            rows.append(
                dict(
                    n=n,
                    quantity=Q[k],
                    Mz=mz,
                    iteration=step,
                    role=role,
                    direction=direction,
                    analytic=value,
                    Rf=rf,
                    analytic_minus_Rf=value - rf,
                    abs_Rf_minus_Rc=dc,
                    D_tight_minus_std=shift,
                    Rf_std_minus_tight=change,
                )
            )
            if direction == "bla" and role in ("production", "last"):
                errors[n, Q[k], mz] = abs(value - rf)

    for k, tag in enumerate(TAGS):
        add(
            16,
            k,
            [3072, 3072, 4096][k],
            None,
            DATA / f"C16/{tag}/derivative.npz",
            "tight",
        )
    timings = read(OUT / "timings/TIMINGS.json")
    for n in [16, 20]:
        entries = [
            r
            for r in timings
            if r["kind"] == "prod" and r["system"].startswith(f"C{n}H")
        ]
        if n == 20:
            add(
                20,
                0,
                2048,
                None,
                RUNS / "C20_S0_assemble/A3/c20_55695052_final/derivative.npz",
                "tight",
            )
        for r in entries:
            k = Q.index(r["quantity"])
            mz, it = r["Mz"], r["stop_iteration"]
            if it is not None:
                add(
                    n,
                    k,
                    mz,
                    it,
                    Path(r["dir"]) / f"derivatives/iter_{it:03d}.npz",
                    "production",
                )
            if n == 20 and k and mz == 1024:
                last = r["iterates"][-1]["iteration"]
                add(n, k, mz, last, Path(r["dir"]) / "derivative.npz", "final saved")
    c24 = read(OUT / "C24/P2_C24_RESULT.json")["cells"]
    for name, r in sorted(c24.items()):
        add(
            24,
            Q.index(r["quantity"]),
            r["Mz"],
            r["iterations_last_attempt"],
            P / f"P2_C24/{name}/run/derivative.npz",
            "last",
        )
    write("all_projections", rows)
    main = []
    for r in rows:
        n, mz, q = r["n"], r["Mz"], r["quantity"]
        if n == 16 and q != "grad_s0" and mz == 1024:
            continue
        if n == 20 and (mz == 512 or (r["role"] == "final saved" and q == "nac_01")):
            continue
        if n == 24 and q == "grad_s0" and mz == 512:
            continue
        main.append(r)
    write("table2_fd", main)
    np.testing.assert_allclose(
        [r["analytic_minus_Rf"] for r in main],
        np.array(
            [
                -2.732e-9,
                -4.898e-9,
                1.962e-8,
                -1.685e-8,
                4.558e-8,
                -3.813e-8,
                4.733e-8,
                2.213e-7,
                -8.295e-7,
                -1.118e-8,
                1.556e-9,
                1.383e-8,
                1.387e-7,
                -1.114e-7,
                1.183e-7,
                -2.2e-8,
                7.3e-8,
                -5e-8,
                -7.9e-9,
                2.9e-7,
                -8.8e-7,
                -4.1e-9,
                1.690e-7,
                -5.7e-8,
                -3.4e-9,
                1.3e-7,
                6.9e-9,
                2.8e-8,
                -4.2e-7,
            ]
        ),
        rtol=0.025,
    )
    return errors


def cost_table(fci, projected):
    rows = []
    for r in read(OUT / "timings/TIMINGS.json"):
        if r["kind"] == "fci":
            rows.append(
                dict(
                    n=12,
                    quantity="FCI all",
                    Mz=None,
                    iteration=None,
                    rho=None,
                    error=None,
                    wall_min=r["total_min"],
                    peak_GiB=r["peak_rss_gib"],
                    setup_min=None,
                    job_stop=None,
                )
            )
        if r["kind"] != "prod":
            continue
        n = int(r["system"].split("H")[0][1:])
        it, q, mz = r["stop_iteration"], r["quantity"], r["Mz"]
        k = Q.index(q)
        error = None
        if it is not None:
            if n == 12:
                error = fci[q]
            elif n == 16:
                v = array(Path(r["dir"]) / f"derivatives/iter_{it:03d}.npz")
                error = metric(v, array(DATA / f"C16/{TAGS[k]}/derivative.npz"), k)
            else:
                error = projected[n, q, mz]
        rows.append(
            dict(
                n=n,
                quantity=q,
                Mz=mz,
                iteration=it,
                rho=r["stop_rho"],
                error=error,
                wall_min=r["wall_to_stop_min"],
                peak_GiB=r["peak_rss_gib"],
                setup_min=r["setup_rhs_min"],
                job_stop=r["job_stop_reason"],
            )
        )
    for r in read(OUT / "C24/P2_C24_RESULT.json")["cells"].values():
        q, mz = r["quantity"], r["Mz"]
        rows.append(
            dict(
                n=24,
                quantity=q,
                Mz=mz,
                iteration=r["iterations_last_attempt"],
                rho=r["final_r"],
                error=projected[24, q, mz],
                wall_min=r["iterates"][-1]["wall_since_start_s"] / 60,
                peak_GiB=r["peak_rss_gib"],
                setup_min=r["per_iteration"][0]["wall_since_start_s"] / 60,
                job_stop=r["stop_reason"],
            )
        )
    write("si_timings", rows)

    def include(r):
        n, q, mz = r["n"], r["quantity"], r["Mz"]
        if n == 16:
            return mz == 512 or q == Q[0]
        if n == 20:
            return mz == 1024
        if n == 24:
            return mz == 1024 or q != Q[0]
        return True

    main = sorted(
        filter(include, rows),
        key=lambda r: (
            r["n"],
            -(r["Mz"] or 0) if r["n"] == 24 else (r["Mz"] or 2048),
            Q.index(r["quantity"]) if r["quantity"] in Q else 3,
        ),
    )
    write("table3_cost", main)
    np.testing.assert_allclose(
        [r["wall_min"] for r in main],
        [
            14.8,
            14.8,
            16.2,
            10.9,
            23.0,
            15.8,
            25.2,
            45.5,
            77.4,
            84.9,
            124.9,
            248.3,
            87.0,
            103.3,
        ],
        atol=0.0501,
        rtol=0,
    )


def calibration():
    """Check each retained vector, including both distinct ev004 records."""
    compare_csv(OUT / "c20_s0.csv", RUNS / "compare/C20_S0_BLA_COMPARISON.csv")
    compare_csv(OUT / "c16_s1.csv", RUNS / "compare/C16_S1_FD_COMPARISON.csv")
    rows = []
    references = {
        "C20H22": iter(read(OUT / "c20_s0.json")["rows"]),
        "C16H18": iter(read(OUT / "c16_s1.json")["rows"]),
    }
    with (DATA / "calibration/calibration_points.csv").open() as f:
        for row in csv.DictReader(f):
            system = row["system"]
            it = row["iteration"]
            if it.isdigit():
                path = (
                    (DATA / row["source"]).parent
                    / "derivatives"
                    / f"iter_{int(it):03d}.npz"
                )
                k = 2 if "NAC" in row["quantity"] else 0
                exact = (
                    array(C / "C8/fci.npz", "nac" if k else "grad")
                    if system == "C8H10"
                    else array(DATA / "C16/S0/derivative.npz")
                )
                error = metric(array(path), exact, k)
                rho = read(path.with_suffix(".json"))["true_residual_relative"]
            else:
                item = next(references[system])
                path = item["npz"]
                error = item["max_abs_directional_error"]
                rho = item["r_recomputed"]
            np.testing.assert_allclose(
                [error, rho],
                [float(row["error"]), float(row["rho"])],
                atol=1e-15,
                rtol=1e-10,
            )
            rows.append(dict(row, vector=str(path), error=error, rho=rho))
    if len(rows) != 78:
        raise ValueError("Expected 78 calibration points")
    write("calibration", rows)


def spectra():
    rows = []
    for n, labels in [
        (12, ["Psi0", "grad_s0_Mz1024", "grad_s1_Mz1024", "nac_01_Mz1024"]),
        (
            16,
            [
                "Psi0",
                "S0grad_Mz3072_r2.0e-9",
                "S1grad_Mz3072_r1.6e-8",
                "NAC_Mz4096_r9.8e-9",
            ],
        ),
    ]:
        base = P / "P1b_spectra" / ("C16" if n == 16 else "C12/M256")
        items = read(base / "spectra_summary.json")["items"]
        with np.load(base / "spectra.npz") as z:
            for label in labels:
                prefix = f"C{n}_M256/{label}"
                names = (
                    [prefix]
                    if label == "Psi0"
                    else [prefix + f"/z{i}" for i in range(3)]
                )
                largest = max(names, key=lambda name: items[name]["norm2_native"])
                for b in range(n - 1):
                    counts = {}
                    for name in names:
                        sigma = z[name.replace("/", "__") + f"__b{b:02d}__sigma"]
                        prob = sigma**2 / np.sum(sigma**2)
                        tail = np.r_[np.cumsum(prob[::-1])[::-1][1:], 0.0]
                        k = int(np.flatnonzero(tail < 1e-8)[0]) + 1
                        if k != items[name]["bonds"][b]["k_for_eps"]["1e-08"]:
                            raise ValueError(
                                f"Multiplet count mismatch at {name} bond {b + 1}"
                            )
                        counts[name] = k
                    rows.append(
                        dict(
                            n=n,
                            response=label,
                            bond=b + 1,
                            selected=largest,
                            z0=counts.get(prefix + "/z0"),
                            z1=counts.get(prefix + "/z1"),
                            z2=counts.get(prefix + "/z2"),
                            selected_count=counts[largest],
                            max_over_components=max(counts.values()),
                        )
                    )
    np.testing.assert_equal(
        [r["selected_count"] for r in rows if r["bond"] == r["n"] // 2],
        [37, 143, 552, 165, 41, 192, 1022, 191],
    )
    write("multiplets", rows)


def applications():
    traj = []
    for name in ("C16_traj_s1", "C16_traj_half", "C20_traj_s1_mz1024"):
        base = APP / name
        state = read(base / "traj_state.json")
        dt = state["dt_fs"] * 41.341373335
        with np.load(base / "arrays.npz") as z:
            m = (
                np.array([12.0 if a == "C" else 1.00782503207 for a in z["atoms"]])[
                    :, None
                ]
                * 1822.888486209
            )
            x = z["coords_bohr"]
            grad = z["g1"]
            velocity = np.zeros_like(x)
            np.testing.assert_array_equal(z["step"], z["g1_step"])
            ac = -grad / m
            velocity[1:] = np.cumsum((ac[1:] + ac[:-1]) * dt / 2, axis=0)
            np.testing.assert_allclose(
                x[1:],
                x[:-1] + velocity[:-1] * dt + 0.5 * ac[:-1] * dt**2,
                atol=2e-12,
                rtol=0,
            )
            e = z["e_states"]
            total = e[:, 1] + 0.5 * np.sum(m * velocity**2, axis=(1, 2))
            np.testing.assert_allclose(
                total, [r["e_tot"] for r in state["rows"]], atol=2e-12, rtol=0
            )
            nac = dict(zip(z["nac_step"], z["nac"]))
            analytic, overlap = [], []
            for i, key in enumerate(z["step"]):
                if key not in nac:
                    continue
                t = float(np.sum(nac[key] * velocity[i]))
                np.testing.assert_allclose(t, state["rows"][i]["v_dot_nac"], atol=1e-14)
                if i == 0 or z["step"][i - 1] not in nac:
                    continue
                p = read(base / "steps" / key / "point_result.json")
                O = (
                    np.array(p["overlap_prev_new"])
                    * np.array(p["root_signs_applied"])[None, :]
                )
                overlap.append((O[0, 1] - O[1, 0]) / (2 * dt))
                analytic.append(
                    (t + np.sum(nac[z["step"][i - 1]] * velocity[i - 1])) / 2
                )
                np.testing.assert_allclose(
                    [overlap[-1], analytic[-1]],
                    [
                        state["rows"][i]["tdc_overlap_01"],
                        state["rows"][i]["tdc_analytic_mid_01"],
                    ],
                    atol=1e-14,
                )
            rms = (
                100
                * np.linalg.norm(np.subtract(analytic, overlap))
                / np.linalg.norm(analytic)
                if analytic
                else None
            )
            gap = (e[:, 1] - e[:, 0]) * EV
            drift = 1000 * (total - total[0])
            traj.append(
                dict(
                    name=name,
                    steps=len(x) - 1,
                    dt_fs=state["dt_fs"],
                    min_gap_eV=min(gap),
                    gap_time_fs=np.argmin(gap) * state["dt_fs"],
                    drift_5fs_mEh=drift[round(5 / state["dt_fs"])],
                    drift_end_mEh=drift[-1],
                    max_abs_drift_mEh=max(abs(drift)),
                    intervals=len(overlap),
                    relative_rms_percent=rms,
                )
            )
    np.testing.assert_allclose(
        [traj[0]["relative_rms_percent"], traj[2]["relative_rms_percent"]],
        [1.530079, 1.771336],
        atol=1e-6,
    )
    write("trajectories", traj)
    opt = APP / "C16_opt_s1_meci"
    lengths = []
    for k in range(2):
        coords = np.loadtxt(opt / f"S{k}MIN.xyz", skiprows=2, usecols=(1, 2, 3))[:16]
        p = coords - coords.mean(axis=0)
        order = np.argsort(p @ np.linalg.eigh(p.T @ p)[1][:, -1])
        lengths.append(np.linalg.norm(np.diff(coords[order], axis=0), axis=1))
    write(
        "minima_bonds",
        [
            dict(bond=i + 1, S0_A=a, S1_A=b, change_A=b - a)
            for i, (a, b) in enumerate(zip(*lengths))
        ],
    )
    print(
        "Time coupling RMS differences (%)",
        *[round(t["relative_rms_percent"], 6) for t in traj if t["intervals"]],
    )


def supporting():
    x = array("inputs/C16/reference.npz", "coords_bohr")
    y = x - x.mean(0)
    perm = np.linalg.norm(y[:, None] + y[None, :], axis=2).argmin(1)
    rows = []
    for tag in TAGS:
        v = array(DATA / f"C16/{tag}/derivative.npz")
        rows.append(
            dict(
                quantity=tag,
                norm=np.linalg.norm(v),
                max_abs=abs(v).max(),
                ungerade=np.linalg.norm((v + v[perm]) / 2),
                max_z=abs(v[:, 2]).max(),
                translation=np.linalg.norm(v.sum(0)),
            )
        )
    write("symmetry", rows)
    rows = []
    for n in (4, 8, 16):
        c = read(C / f"arithmetic/C{n}_component.json")["comparisons"]
        rows.append(
            dict(n=n, **{r["label"]: r["rhs_component_difference"] for r in c[:3]})
        )
    write("rhs", rows)
    rows = []
    for q in ["gradient", "nac"]:
        for method in ["FCI", "MPS"]:
            records = [
                read(p)
                for p in sorted((C / "C8/timings").glob(f"C8_{q}_*_{method}.json"))
            ]
            times = [d["timings"]["primary_derivative"] for d in records]
            rows.append(
                dict(
                    quantity=q,
                    method=method,
                    wall_s=np.median([r["wall_s"] for r in times]),
                    cpu_s=np.median([r["cpu_s"] for r in times]),
                    peak_GiB=max(r["peak_process_rss_KiB"] for r in records) / 2**20,
                )
            )
    write("C8_cost", rows)
    records = C / "C8/solvers"
    exact = array(records / "fci.npz", "grad")
    cost = []
    for method in ("adaptive", "flexible"):
        runs = sorted(records.glob("*_" + method))
        times = [read(d / "result.json")["execution_wall_s"] for d in runs]
        errors = [metric(array(d / "derivative.npz"), exact, 0) for d in runs]
        cost.append(
            dict(method=method, median_s=np.median(times), max_error=max(errors))
        )
    write("C8_solvers", cost)
    np.testing.assert_allclose(
        [c["median_s"] for c in cost], [1041.548, 470.040], atol=0.001
    )
    for mz, loc in [
        (512, RUNS / "prod_20261211/C16_S0_Mz512"),
        (1024, RUNS / "C16_Mz/Mz1024"),
    ]:
        times = []
        for line in (loc / "iterations.jsonl").read_text().splitlines():
            rec = json.loads(line)
            i = rec["iteration"]
            if i > 0:
                assembled = read(loc / f"derivatives/iter_{i:03d}.json")
                times.append(
                    dict(
                        iteration=i,
                        pre_min=rec["wall_since_start_s"] / 60,
                        post_min=assembled["wall_since_start_s"] / 60,
                    )
                )
        write(f"C16_S0_Mz{mz}_assembly", times)
    profile = read(DATA / "C16/S1/result.json")["phase_profiles"]["after_primary"][
        "rows"
    ]
    write(
        "C16_profile",
        [
            dict(operation=k, calls=r["calls"], inclusive_wall_s=r["inclusive_wall_s"])
            for k, r in profile.items()
        ],
    )
    rows = []
    for key in (
        "C16/gradient_history",
        "C16/S1_history",
        "C16/nac_history",
        "C20/response_52790493",
    ):
        d = read(DATA / key / "result.json")
        history = d.get("solver_progress", d.get("flexible_progress"))["history"]
        for h in history:
            rows.append(
                dict(
                    series=key,
                    iteration=h["iteration"],
                    wall_h=h["wall_s"] / 3600,
                    estimated=h.get("projected_relative"),
                    rho=(h.get("certificate") or {}).get("true_residual_relative"),
                )
            )
    write("residual_history", rows)
    rows = []
    for file in [
        "controls/C8/gradient.json",
        "controls/C8/nac.json",
        "C16/S0/result.json",
        "C16/S1_reapply/result.json",
        "C16/NAC/result.json",
    ]:
        d = read(DATA / file)
        c = d.get("same_M", d["certificate"])
        higher = (
            d.get("higher_M")
            or d.get("legacy_cutoff_higher_rank")
            or d["higher_M_reapplication"]["certificate"]
        )
        rows.append(
            dict(
                source=file,
                rho=c["true_residual_relative"],
                rho_higher=higher["true_residual_relative"],
            )
        )
    write("reapplication", rows)
    a = array(RUNS / "prod_20261211/C20_S0_Mz1024/derivative.npz")
    v = np.column_stack(
        [a]
        + [
            array(RUNS / f"prod_20261211/C20_{q}_Mz1024/derivative.npz")
            for q in TAGS[1:]
        ]
    )
    tex = (DATA / "tables/v7_c20_arrays.tex").read_text().splitlines()
    np.testing.assert_allclose(
        v,
        [
            [float(s) for s in line.strip().rstrip("\\").split("&")[1:]]
            for line in tex
            if "&" in line
        ],
        atol=5.01e-8,
        rtol=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plots", action="store_true", help="draw numerical panels with Matplotlib"
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(exist_ok=True)
    collect()
    systems()
    errors = fci_table()
    projected = projections(endpoint_stencils())
    cost_table(errors, projected)
    calibration()
    spectra()
    applications()
    supporting()
    if args.plots:
        run("analysis/plot.py")
    print(
        "Tables 1–3, supporting data and figure exports verified. Results are in build/."
    )


if __name__ == "__main__":
    main()
