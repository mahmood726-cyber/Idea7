"""
Generate the fixed inputs shared by the Python tests and the R reference
(tests/b4_reference/reference.R). Deterministic: re-running rewrites identical files.

    python tests/b4_reference/make_inputs.py
    Rscript --vanilla tests/b4_reference/reference.R

Files written next to this script:
    ipd.csv         IPD with an ID column, two covariates, treatment, binary outcome
    stc_target.csv  pseudo-IPD of the target population for STC g-computation
    boot_idx.csv    500 bootstrap resamples (0-based row indices, one resample per row)
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N = 100
N_BOOT = 500  # MAIC._bootstrap_variance_maic draws exactly 500 resamples


def main():
    rng = np.random.default_rng(20261204)
    ipd = pd.DataFrame({
        'ID': np.arange(1001, 1001 + N),
        'age': np.round(rng.normal(50, 8, N), 3),
        'male': rng.binomial(1, 0.4, N).astype(float),
    })
    ipd['trt'] = rng.binomial(1, 0.5, N)
    eta = -0.5 + 0.7 * ipd['trt'] + 0.03 * (ipd['age'] - 50) + 0.3 * ipd['male']
    ipd['y'] = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    ipd.to_csv(HERE / 'ipd.csv', index=False)

    tgt = pd.DataFrame({
        'age': np.round(rng.normal(54, 8, 300), 3),
        'male': rng.binomial(1, 0.5, 300).astype(float),
    })
    tgt.to_csv(HERE / 'stc_target.csv', index=False)

    idx = rng.integers(0, N, size=(N_BOOT, N))
    np.savetxt(HERE / 'boot_idx.csv', idx, fmt='%d', delimiter=',')


if __name__ == '__main__':
    main()
