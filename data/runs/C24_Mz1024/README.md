# C₂₄H₂₆ S₁ gradient and S₀/S₁ NAC at *M*<sub>z</sub> = 1024

These runs repeat the C₂₄H₂₆ S₁ gradient and NAC of [P2_C24](../p1p2_20261211/P2_C24) at *M*<sub>z</sub> = 1024 instead of 512. They start from a zero response with the same reference, tolerance (ρ ≤ 10⁻⁵), stall rule (the best residual must halve over two iterations), limit of eight iterations and 16 threads. They supply the *M*<sub>z</sub> = 1024 rows for these two derivatives in Tables 2 and 3 and in the Supporting Information.

| Derivative | Iterations | Final ρ | Stop | BLA projection − *R*<sub>f</sub> | Wall time | Peak memory |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| S₁ gradient | 4 | 6.53 × 10⁻⁴ | stalled | +2.6 × 10⁻⁸ Eh/bohr | 233.7 min | 18.4 GiB |
| S₀/S₁ NAC | 4 | 4.27 × 10⁻⁴ | stalled | −2.6 × 10⁻⁷ bohr⁻¹ | 243.4 min | 18.9 GiB |

The finite-difference reference *R*<sub>f</sub> uses standard endpoints for the gradient and tight endpoints for the NAC, as in Table 2. [P2_C24_Mz1024_RESULT.csv](P2_C24_Mz1024_RESULT.csv) and [.json](P2_C24_Mz1024_RESULT.json) give the projections, finite-difference references, timings and the full-vector change between *M*<sub>z</sub> = 512 and 1024 (`cross_Mz`). [P2_C24_Mz1024_ITERATES.csv](P2_C24_Mz1024_ITERATES.csv) lists every iteration. The jobs were preempted and resumed from per-iteration checkpoints; each attempt has its own `run*` directory, and the last one (`grad_s1_Mz1024/run_r3`, `nac_01_Mz1024/run_r6`) holds the complete history. [SPEC_C24_Mz1024.json](SPEC_C24_Mz1024.json) lists the inputs.
