#!/usr/bin/env python3
"""Run both optimizations and compare three Cartesian derivatives of butadiene."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[1] / "inputs/C4/C4_original.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for small result files")
    out = parser.parse_args().out
    if out:
        out = out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="c4h6-") as tmp:
        work = Path(tmp)
        env = dict(os.environ, OMP_NUM_THREADS="2", OMP_THREAD_LIMIT="2",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                   PYSCF_TMPDIR=tmp, TMPDIR=tmp, PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)
        for stage in ("reference", "fci", "gradient", "s1", "nac"):
            tick = time.monotonic()
            dest = work / stage
            derivative = stage in ("gradient", "s1", "nac")
            script = "response" if derivative else stage
            args = [sys.executable, "-B", "-u", str(HERE / f"{script}.py"),
                    "--input", str(INPUT), "--out", str(dest)]
            if stage != "reference":
                args.extend(["--reference", str(work / "reference")])
            if derivative:
                args.extend(["--exact", str(work / "fci"), "--quantity", stage])
            proc = subprocess.run(args, cwd=work, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
            if proc.returncode:
                sys.stderr.write(proc.stdout)
                raise SystemExit(f"{stage} failed ({proc.returncode})")
            result = json.loads((dest / "result.json").read_text())
            if not (result["complete"] and result["passed"]):
                raise SystemExit(f"{stage} failed its numerical checks")
            if out:
                for name in ("result.json", "derivative.npz", "exact_arrays.npz", "reference.npz"):
                    if (dest / name).exists():
                        shutil.copyfile(dest / name, out / f"{stage}_{name}")
            msg = f"{stage:10s} {time.monotonic() - tick:6.1f} s"
            if derivative:
                rho = result["certificate"]["true_residual_relative"]
                label = "L2 (phase aligned)" if stage == "nac" else "max abs"
                msg += f"   {label} = {result['FCI_error']:.8e}   rho = {rho:.6e}"
            print(msg, flush=True)
    print(f"All comparisons passed in {time.monotonic() - start:.2f} s")


if __name__ == "__main__":
    main()
