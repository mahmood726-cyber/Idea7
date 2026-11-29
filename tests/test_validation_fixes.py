"""
Regression tests for defects found by the R (maicplus / glm) validation of paper 35.

Each test uses an independent reference implementation (Newton's method) so it does not
depend on the code under test.
"""

import time

import numpy as np
import pandas as pd
import pytest

from population_adjustment import MAIC, STC


def _data(seed=7, n=150):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        'age': rng.normal(50, 8, n),
        'male': rng.binomial(1, 0.4, n).astype(float),
    })
    df['trt'] = rng.binomial(1, 0.5, n)
    eta = -0.5 + 0.7 * df['trt'] + 0.03 * (df['age'] - 50) + 0.3 * df['male']
    df['y'] = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    return df


def _maic_weights(X, target):
    """Exponential-tilting weights balancing X to target (Newton on the convex dual)."""
    Xc = X - target
    a = np.zeros(X.shape[1])
    for _ in range(100):
        w = np.exp(Xc @ a)
        g = Xc.T @ w
        H = (Xc * w[:, None]).T @ Xc
        step = np.linalg.solve(H, g)
        a -= step
        if np.max(np.abs(step)) < 1e-14:
            break
    w = np.exp(Xc @ a)
    return w / w.sum() * len(w)


def _weighted_rd(y, t, w):
    return np.sum(w * y * t) / np.sum(w * t) - np.sum(w * y * (1 - t)) / np.sum(w * (1 - t))


COVS = ['age', 'male']
TARGET = pd.DataFrame({'age': [53.0], 'male': [0.5]})


def test_maic_bootstrap_rebalances_to_target():
    """Bootstrap SE must come from replicates balanced to the target means (TSD 18)."""
    df = _data()
    seed = 11
    res = MAIC(random_state=seed).fit(df, TARGET, COVS, 'y', 'trt', outcome_type='binary')
    np.random.seed(seed)
    X = df[COVS].to_numpy(float)
    tgt = TARGET[COVS].to_numpy(float).ravel()
    effects = []
    for _ in range(500):
        idx = np.random.choice(len(df), size=len(df), replace=True)
        w = _maic_weights(X[idx], tgt)
        effects.append(_weighted_rd(df['y'].to_numpy()[idx], df['trt'].to_numpy()[idx], w))
    assert res.standard_error == pytest.approx(np.std(effects), rel=1e-6, abs=1e-6)


def test_maic_bootstrap_ignores_non_covariate_columns():
    """An ID column in the IPD must not change the bootstrap SE."""
    df = _data()
    with_id = df.copy()
    with_id.insert(0, 'ID', np.arange(1, len(df) + 1))
    se1 = MAIC(random_state=3).fit(df, TARGET, COVS, 'y', 'trt').standard_error
    se2 = MAIC(random_state=3).fit(with_id, TARGET, COVS, 'y', 'trt').standard_error
    assert np.isfinite(se2)
    assert se1 == se2


def test_maic_refuses_target_outside_ipd_range():
    """No overlap: a target mean outside the IPD covariate range has no MAIC solution."""
    df = _data()
    bad = pd.DataFrame({'age': [df['age'].max() + 5], 'male': [0.5]})
    t0 = time.time()
    with pytest.raises(ValueError, match='overlap'):
        MAIC(random_state=1).fit(df, bad, COVS, 'y', 'trt')
    assert time.time() - t0 < 30


def test_maic_weights_match_exact_solution():
    df = _data()
    res = MAIC(random_state=1).fit(df, TARGET, COVS, 'y', 'trt')
    w = _maic_weights(df[COVS].to_numpy(float), TARGET[COVS].to_numpy(float).ravel())
    np.testing.assert_allclose(res.weights, w, rtol=1e-6, atol=1e-6)


def _in_hull(X, t):
    """Target strictly inside the convex hull of X (LP max-margin)."""
    from scipy.optimize import linprog
    n, p = X.shape
    c = np.zeros(n + 1)
    c[-1] = -1.0
    A_eq = np.vstack([np.hstack([X.T, np.zeros((p, 1))]), np.hstack([np.ones((1, n)), [[0.0]]])])
    res = linprog(c, A_ub=np.hstack([-np.eye(n), np.ones((n, 1))]), b_ub=np.zeros(n), A_eq=A_eq,
                  b_eq=np.concatenate([t, [1.0]]), bounds=[(None, None)] * (n + 1), method='highs')
    return res.status == 0 and -res.fun > 1e-12


def test_maic_bootstrap_skips_resamples_without_solution():
    """Resamples whose covariates cannot reach the target (outside the convex hull) have no
    MAIC weights; they must be excluded, not averaged in as non-converged optimiser output."""
    df = _data(seed=21, n=60)
    X = df[COVS].to_numpy(float)
    target = pd.DataFrame({'age': [np.quantile(X[:, 0], 0.93)], 'male': [0.75]})
    tgt = target[COVS].to_numpy(float).ravel()
    seed = 5
    res = MAIC(random_state=seed).fit(df, target, COVS, 'y', 'trt', outcome_type='binary')
    np.random.seed(seed)
    effects, n_out = [], 0
    for _ in range(500):
        idx = np.random.choice(len(df), size=len(df), replace=True)
        if not _in_hull(X[idx], tgt):
            n_out += 1
            continue
        w = _maic_weights(X[idx], tgt)
        effects.append(_weighted_rd(df['y'].to_numpy()[idx], df['trt'].to_numpy()[idx], w))
    assert n_out > 0  # the scenario really contains resamples without a solution
    assert res.standard_error == pytest.approx(np.std(effects), rel=1e-6, abs=1e-6)


def test_maic_default_tolerance_reaches_exact_weights():
    """With the default tolerance the weights must match the exact solution closely even when
    the target is far from the IPD means (large weights)."""
    df = _data(seed=9)
    target = pd.DataFrame({'age': [df['age'].mean() + 1.0 * df['age'].std(ddof=0)], 'male': [0.6]})
    res = MAIC(random_state=1).fit(df, target, COVS, 'y', 'trt')
    w = _maic_weights(df[COVS].to_numpy(float), target[COVS].to_numpy(float).ravel())
    np.testing.assert_allclose(res.weights, w, rtol=1e-9, atol=1e-9)


def _logit_mle(D, y):
    b = np.zeros(D.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-D @ b))
        step = np.linalg.solve((D * (p * (1 - p))[:, None]).T @ D, D.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-14:
            break
    return b


def test_stc_logistic_is_unpenalised():
    """TSD 18 STC uses the maximum-likelihood outcome regression (no ridge penalty)."""
    df = _data(n=200)
    rng = np.random.default_rng(5)
    tgt = pd.DataFrame({'age': rng.normal(54, 8, 300), 'male': rng.binomial(1, 0.5, 300).astype(float)})
    res = STC(outcome_model='logistic', include_interaction=True, random_state=1,
              bootstrap_samples=20).fit(df, tgt, COVS, 'y', 'trt', outcome_type='binary')
    X = df[COVS].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    t = df['trt'].to_numpy(float)[:, None]
    D = np.hstack([np.ones((len(df), 1)), Z, t, Z * t])
    b = _logit_mle(D, df['y'].to_numpy(float))
    Zt = (tgt[COVS].to_numpy(float) - mu) / sd
    one = np.ones((len(tgt), 1))
    p1 = 1 / (1 + np.exp(-np.hstack([one, Zt, one, Zt]) @ b))
    p0 = 1 / (1 + np.exp(-np.hstack([one, Zt, 0 * one, 0 * Zt]) @ b))
    assert res.effect_estimate == pytest.approx(np.mean(p1 - p0), rel=1e-6, abs=1e-6)
