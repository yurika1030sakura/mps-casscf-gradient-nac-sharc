#!/usr/bin/env python3
"""Draw the numerical panels of the five manuscript figures, SI comparison and TOC."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "figdata"
OUT = ROOT / "build/figures"
BLUE, ORANGE, GREEN, INK = "#1465ac", "#c55016", "#04855e", "#243345"
COLORS = {"C8H10": GREEN, "C16H18": BLUE, "C20H22": ORANGE}
Q = [r"$\nabla E_0$", r"$\nabla E_1$", r"$d_{01}$"]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.45,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    }
)


def load(name):
    return json.loads((F / (name + ".json")).read_text())


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.11)
    plt.close(fig)


def scale(ax):
    ax.set_aspect("equal")
    ax.set_axis_off()


def concept():
    mem = load("memory_wall_v8")
    fc = mem["FCI"]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11, 4.3), layout="constrained", width_ratios=[1.4, 1]
    )
    a.set_title("a    Polyene active spaces", loc="left")
    a.text(26, 6.1, "Determinants", ha="right")
    for y, n in enumerate([24, 20, 16, 12, 8, 4]):
        xyz = np.loadtxt(
            F / f"geom/C{n}H{n + 2}_FC.xyz"
            if n >= 16
            else ROOT
            / f"inputs/C{n}"
            / ("C4_original.xyz" if n == 4 else f"C{n}H{n + 2}.xyz"),
            skiprows=2,
            usecols=(1, 2),
        )[:n]
        x = np.arange(n) * 0.78
        z = y + 0.34 * (xyz[:, 1] - xyz[:, 1].mean())
        a.plot(x, z, color=INK)
        for j in range(0, n, 2):
            a.plot(x[j : j + 2], z[j : j + 2] - 0.065, color=INK, lw=0.8)
        a.text(-0.9, y, f"CAS({n},{n})", ha="right", va="center")
        count = fc["determinant_count"][fc["k"].index(n)]
        a.text(26, y, f"{count:,}", ha="right", va="center")
    a.set(xlim=(-6, 26.5), ylim=(-0.5, 6.5))
    a.axis("off")
    b.set_title("b    Storage and measured memory", loc="left")
    for name, style, label in [
        ("determinant_vector_GiB", "-", "Determinants"),
        ("singlet_CSF_vector_GiB", "--", "Singlet CSFs"),
    ]:
        b.semilogy(fc["k"], fc[name], style, color=INK, label=label)
    for tag, label, fill in [
        ("production", "Production", BLUE),
        ("tightly_converged", "Large response dimension", "white"),
    ]:
        r = mem[tag]
        b.scatter(
            r["k"],
            r["peak_rss_GiB"],
            edgecolors=BLUE,
            facecolors=fill,
            label=label,
            zorder=3,
        )
    b.set(
        xlabel="Active orbitals",
        ylabel="Memory (GiB)",
        xticks=[4, 8, 12, 16, 20, 24, 28],
    )
    b.legend(loc="upper left")
    save(fig, "fig1_concept")


def scatter(ax, d, toc=False):
    guides = [d["reference_line"]] if toc else d["reference_lines"]
    for line in guides:
        ax.loglog(
            line["rho"],
            line["error"],
            line["linestyle"],
            color="#8d98a7",
            lw=1,
            label=f"{line['slope']:g} ρ",
        )
    seen = set()
    for s in d["series"]:
        key = s["system"]
        color = COLORS[key]
        ax.scatter(
            s["rho"],
            s["error"],
            s=18,
            marker=s["marker"],
            edgecolors=color,
            facecolors=color if s["filled"] else "none",
            label=key if key not in seen else None,
        )
        seen.add(key)
    ax.set(xlabel="Relative residual ρ", ylabel="Derivative error (a.u.)")
    ax.legend(ncols=2, loc="upper left", fontsize=7)
    if not toc:
        ax.set(xlim=d["rho_limits"], ylim=d["error_limits"])


def response():
    d = load("ladder")["panels"]
    cal = load("calibration")["panels"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained")
    for i, ax in enumerate(axes[0]):
        panel = "abc"[i]
        for j, s in enumerate(d[panel]["series"]):
            ax.loglog(
                s["M_z_over_M"],
                s["error"],
                "o-",
                ms=3,
                color=plt.cm.Blues(0.4 + 0.19 * j),
                label=f"M = {s['M']}",
            )
        ax.set(
            xlabel=r"$M_z/M$",
            ylabel="Error vs FCI (a.u.)",
            title=panel + "    C12   " + Q[i],
        )
        ax.set_xticks([0.5, 1, 2, 4], ["½", "1", "2", "4"])
        ax.minorticks_off()
        if not i:
            ax.legend()
    a, b, c = axes[1]
    for s, label, col in zip(
        d["d"]["series"], [r"$\Psi_0$"] + Q, [INK, BLUE, "#ac3d78", ORANGE]
    ):
        a.semilogy(
            s["bond_1based"], s["multiplet_count"], ".-", ms=5, label=label, color=col
        )
    a.set(
        title="d    C16   Discarded weight < 10⁻⁸", xlabel="Bond", ylabel="Multiplets"
    )
    a.legend(ncols=2, loc="lower center")
    scatter(b, cal["a"])
    b.set_title("e    Calibration")
    c.axhspan(*cal["b"]["production_band_rho"], color="#e5e9ec")
    for s in cal["b"]["series"]:
        ratio = s["M_z_over_M"]
        c.semilogy(
            s["iteration"],
            s["rho"],
            marker={0.5: "x", 1: "s", 2: "o", 4: "D", 8: "v"}[ratio],
            color=COLORS[s["system"]],
            ms=3,
            mfc="white",
            label=f"{s['system']}, {ratio:g}M",
        )
    c.set(
        title="f    Ground-state gradients",
        xlabel="FGMRES iteration",
        ylabel="Relative residual ρ",
    )
    c.legend(fontsize=7, ncols=2, loc="lower right")
    save(fig, "fig2_response")


def fd_panel(ax, d, k, large, si):
    unit = 1e-6 if k == 2 or si else 1e-7
    ax.axhline(0, color="#8795a2", lw=0.7)
    if not large:
        ax.axhspan(*d["resolution_band_y"], color="#e6e9ec")
    for name, m, col, fill in [
        ("standard", "o", BLUE, BLUE),
        ("tight" if large else "tighter", "s", ORANGE, "white"),
    ]:
        s = d[name]
        ax.plot(
            s["h2_in_1e_minus6_bohr2"],
            np.array(s["analytic_minus_D"]) / unit,
            marker=m,
            mfc=fill,
            ms=4,
            ls="",
            color=col,
        )
    if not si:
        if large:
            r = d["tight" if k == 2 else "standard"]["not_plotted"]
            ax.plot(0, r["analytic_minus_R_f"] / unit, "D", color=INK, ms=3.7)
        else:
            r = d["richardson"]
            ax.errorbar(0, r["y"], yerr=r["yerr"], fmt="D", color=INK, ms=3.7)
    xmax = 1.12 if large and d["system"] == "C24H26" and si else 4.38
    ax.set_xlim(-0.08 * xmax, xmax)
    ax.locator_params(axis="both", nbins=4)


def differences():
    small = load("c16_fd_convergence")["panels"]
    large = load("si_fd_c20_c24")["panels"]
    fig, axes = plt.subplots(3, 5, figsize=(13, 6.9), layout="constrained")
    for i, row in enumerate(axes):
        for j, ax in enumerate(row):
            panel = small[3 * i + j] if j < 3 else large[(j - 3) * 3 + i]
            fd_panel(ax, panel, i, j >= 3, False)
            if i == 0:
                ax.set_title(
                    [
                        "C16   BLA",
                        "C16   C8–C9",
                        "C16   C9=C10",
                        "C20   BLA",
                        "C24   BLA",
                    ][j]
                )
            if j == 0:
                ax.set_ylabel(
                    Q[i] + ("  (10⁻⁷ Eh/bohr)" if i < 2 else "  (10⁻⁶ /bohr)")
                )
    fig.supxlabel("h² (10⁻⁶ bohr²)")
    fig.suptitle(
        "Analytic minus central difference     •  Standard      □  Tight      ◆  Richardson",
        fontsize=11,
    )
    save(fig, "fig3_fd")
    fig, axes = plt.subplots(2, 3, figsize=(9.3, 4.8), layout="constrained")
    for j, ax in enumerate(axes.flat):
        fd_panel(ax, large[j], j % 3, True, True)
        if j < 3:
            ax.set_title(Q[j])
        if j % 3 == 0:
            ax.set_ylabel(["C20", "C24"][j // 3] + "   (10⁻⁶ a.u.)")
    fig.supxlabel("h² (10⁻⁶ bohr²)")
    save(fig, "si_fd_c20_c24")


def vectors():
    d = load("c16_bond_resolved")["panels"]
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 4.4), width_ratios=[1.35, 1], layout="constrained"
    )
    for (ax, b), name, title, sign, color in zip(
        axes,
        ["S1_gradient", "S0_S1_NAC"],
        ["a    S₁ force on carbon", "b    S₀/S₁ NAC on carbon"],
        [-1, 1],
        [BLUE, ORANGE],
    ):
        data = np.loadtxt(
            F / f"geom/C16H18_FC_{name}.csv",
            delimiter=",",
            skiprows=1,
            usecols=(3, 4, 6, 7),
        )
        x, y, u, v = data[:16].T
        ax.plot(x, y, "o-", lw=2, color="#aab3bc", ms=5)
        ax.quiver(
            x,
            y,
            sign * u,
            sign * v,
            angles="xy",
            scale_units="xy",
            scale=np.max(abs(data[:16, 2:])) / 1.1,
            color=color,
            width=0.006,
            zorder=3,
        )
        ax.set(xlim=(-1.7, 20), ylim=(-2.4, 2.7), title=title)
        scale(ax)
        for lo, hi in d["b"]["double_bond_shaded_x_ranges"]:
            b.axvspan(lo, hi, color="#eff1f4")
        b.axhline(0, color=INK, lw=0.65)
        b.set_xticks(range(1, 16, 2))
    x = np.arange(1, 16)
    a, b = axes[:, 1]
    a.bar(x - 0.18, d["b"]["grad_s0_Eh_per_bohr"], 0.36, color=INK, label="S₀")
    a.bar(x + 0.18, d["b"]["grad_s1_Eh_per_bohr"], 0.36, color=BLUE, label="S₁")
    a.legend(ncols=2)
    a.set_ylabel("c    Gradient (Eh/bohr)")
    b.bar(x, d["c"]["d01_per_bohr"], 0.58, color=ORANGE)
    b.set(xlabel="C–C bond", ylabel="d    NAC (bohr⁻¹)")
    save(fig, "fig4_vectors")


def dynamics():
    d = load("application")["panels"]
    fig = plt.figure(figsize=(12.4, 6.2), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    a = fig.add_subplot(grid[0, :2])
    a.set_title("a    C16 minima     ·     C–C length (Å)")
    for i in [0, 1]:
        p = np.loadtxt(F / f"geom/C16H18_S{i}_min.xyz", skiprows=2, usecols=(1, 2))[:16]
        p -= p.mean(axis=0)
        p[:, 1] += 1.4 - 2.8 * i
        a.text(-11, 1.4 - 2.8 * i, ["S₀", "S₁"][i])
        lines = LineCollection(np.stack([p[:-1], p[1:]], axis=1), cmap="coolwarm", lw=4)
        lines.set_array(np.linalg.norm(np.diff(p, axis=0), axis=1))
        lines.set_clim(1.34, 1.49)
        a.add_collection(lines)
        a.scatter(*p.T, s=25, color=INK, zorder=3)
    scale(a)
    fig.colorbar(lines, ax=a, location="bottom", shrink=0.65, aspect=35, pad=0.01)
    axes = [fig.add_subplot(grid[i // 4, i % 4]) for i in range(2, 8)]
    descriptions = [
        ("a", "b    Energy (eV)", None),
        ("b", "c    S₁ − S₀ (eV)", "S1_minus_S0_eV"),
        ("d", "d    BLA (Å)", "central_BLA_angstrom"),
        ("c", "e    NAC norm (bohr⁻¹)", "d01_norm_per_bohr"),
        ("e", "f    TDC (10⁻³ a.u.)", None),
        ("f", "g    Drift (mEh)", "delta_E_tot_mEh"),
    ]
    for ax, (key, label, y) in zip(axes, descriptions):
        ax.set(xlabel="Time (fs)", xlim=(0, 20), title=label)
        if key in "def":
            ax.axhline(0, lw=0.6, color="#89929e")
        for s in d[key]["series"]:
            color = COLORS[s["system"]]
            if y:
                ax.plot(
                    s["time_fs"],
                    s[y],
                    color=color,
                    ls=":" if s["dt_fs"] == 0.25 else "-",
                    label=s["system"],
                )
            elif key == "a":
                for i, ls in enumerate(["--", "-", ":"]):
                    ax.plot(
                        s["time_fs"],
                        s[f"E_S{i}_minus_E_S0_initial_eV"],
                        ls,
                        color=color,
                    )
            else:
                ax.plot(s["time_midpoint_fs"], s["analytic_v_dot_d01"], color=color)
                ax.plot(
                    s["time_midpoint_fs"],
                    s["overlap_01"],
                    "o",
                    ms=3,
                    mfc="white",
                    color=color,
                )
    axes[0].legend(
        [Line2D([], [], ls=ls, color=INK) for ls in ["--", "-", ":"]],
        ["S₀", "S₁", "S₂"],
        ncols=3,
        loc="lower right",
        handlelength=1.2,
        columnspacing=0.7,
    )
    axes[1].legend()
    axes[4].legend(
        [
            Line2D([], [], color=INK),
            Line2D([], [], color=INK, marker="o", ls="", mfc="white"),
        ],
        ["Analytic", "Overlap"],
        loc="upper left",
        fontsize=7,
    )
    axes[5].legend(
        [Line2D([], [], ls=ls, color=INK) for ls in ["-", ":"]],
        ["0.5 fs", "0.25 fs"],
        loc="upper right",
        fontsize=7,
    )
    save(fig, "fig5_dynamics")


def toc():
    d = load("toc")["panels"]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10, 3), width_ratios=[1, 1.65], layout="constrained"
    )
    scatter(a, d["left"], True)
    r = d["right"]
    q = r["quiver"]
    b.add_collection(
        LineCollection(r["bond_segments_xy_angstrom"], colors="#8c9ba8", lw=1.4)
    )
    b.scatter(*np.array(r["carbon_scatter_xy_angstrom"]).T, color=INK, s=10)
    b.quiver(
        q["x_angstrom"],
        q["y_angstrom"],
        q["u_per_bohr"],
        q["v_per_bohr"],
        color=ORANGE,
        angles=q["angles"],
        scale=q["scale"],
        width=q["width"],
    )
    b.set(xlim=(-14, 14), ylim=(-4, 4), title="C20H22    S₀/S₁ nonadiabatic coupling")
    scale(b)
    save(fig, "toc")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    concept()
    response()
    differences()
    vectors()
    dynamics()
    toc()
