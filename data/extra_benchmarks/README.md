# C₈H₁₀ in 6-31G* and the LiF avoided crossing

These records supply the C₈H₁₀/6-31G* and LiF rows of Table 1 and the corresponding Supporting Information tables. Both compare full Cartesian gradients and NACs with FCI-based SA-CASSCF at the same geometry, basis, active space and state weights.

```bash
python data/extra_benchmarks/collect.py
```

rewrites [RESULTS.md](RESULTS.md) and `results_figdata.json` from the stored records. It reads local files only.

| Directory | System | Settings |
| --- | --- | --- |
| [basis/C8_631gd](basis/C8_631gd) | All-trans C₈H₁₀, 6-31G*, π CAS(8,8), three equally weighted singlets | *M* = 128, *M*<sub>z</sub> = 256; production responses to ρ ≤ 10⁻⁵ (at most 10 iterations) and tight continuations to 10⁻⁸ (at most 12) |
| [lif](lif) | LiF, 6-31+G*, σ CAS(2,2) of F 2pσ and Li 2s, two equally weighted ¹Σ⁺ states, 21 bond lengths from 3.0 to 7.0 Å ([GRID.json](lif/GRID.json)) | *M* = 64, *M*<sub>z</sub> = 128, tolerance 10⁻⁹ or the stall rule |

Each calculation directory holds `plan.json` with the settings and `result.json` with the summary and stop reason. The response directories also hold `iterations.jsonl`, with the true residual of every iteration, and `derivatives/iter_NNN.json` and `.npz`, with the Cartesian derivative assembled at that iteration. `ref/` holds the orbitals and energies of the DMRG reference; the MPS tensors are not included. `fci/` holds the FCI-based SA-CASSCF reference, reoptimized from the DMRG orbitals, with its gradients and NAC from the PySCF SA-CASSCF gradient and NAC modules. The reference NAC is ⟨Ψ₀|∂Ψ₁/∂R⟩ with the CSF term.

[tools](tools) contains the scripts that produced the records: `pi_reference.py` and `gen_reference.py` for the DMRG reference, `fci_sacasscf.py` for the FCI-based reference and its derivatives, `prod_driver_p1.py` and `chain_p1.py` for the responses, and `xcollect.py` for the collectors. `common.py` is [drivers/common.py](../../drivers/common.py). The LiF directory keeps the copy of the tools it was run with. All calculations used engine commit 2b974dd ([src/engine.json](../../src/engine.json)).
