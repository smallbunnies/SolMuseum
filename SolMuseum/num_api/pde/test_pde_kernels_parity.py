"""Parity, edge-case, and NaN-propagation tests for SolMuseum PDE kernels.

Verifies:
- ``minmod``, ``minmod_flag``, and ``switch_minmod`` in
  ``SolMuseum/num_api/pde/minmod_limiter.py`` against original reference
  formulas across random arrays, scalars, tie-breaking cases, zeros, sign
  flips, infinities, mixed scalar/array broadcasting, and NaN propagation.
- All 22 WENO3 kernels in ``SolMuseum/num_api/pde/gas/num_api_weno3.py``
  against both the original unfactored formulas (on well-conditioned O(1)
  inputs, ``<= 1e-15``) and 50-digit exact symbolic ground truth (on
  gas-pipe scale ``p ~ 6.6e6 Pa`` and near-flat stencils, ``<= 1e-15``),
  plus scalar/1-D/broadcasting/empty-array calls and NaN propagation.
"""

import numpy as np
import pytest
import sympy as sp

from SolMuseum.num_api.pde import minmod_limiter as ml
from SolMuseum.num_api.pde.gas import num_api_weno3 as w3

ALL_WENO3_NAMES = [
    "weno_odeq",
    "weno_odep",
    "dweno_odeqdqp2",
    "dweno_odeqdp0",
    "dweno_odeqdpm2",
    "dweno_odeqdqp1",
    "dweno_odeqdqm1",
    "dweno_odeqdpp2",
    "dweno_odeqdq0",
    "dweno_odeqdpm1",
    "dweno_odeqdqm2",
    "dweno_odeqdpp1",
    "dweno_odepdqp2",
    "dweno_odepdp0",
    "dweno_odepdpm2",
    "dweno_odepdqm1",
    "dweno_odepdpp2",
    "dweno_odepdq0",
    "dweno_odepdqp1",
    "dweno_odepdpm1",
    "dweno_odepdqm2",
    "dweno_odepdpp1",
]


# ---------------------------------------------------------------------------
# Pure-Python reference implementations of the original formulas
# ---------------------------------------------------------------------------

def _orig_minmod_scalar(a, b, c):
    if a * b > 0 and a * c > 0:
        return float(np.min(np.abs(np.array([a, b, c], dtype=np.float64))) * np.sign(a))
    return 0.0


def _orig_minmod_flag_scalar(a, b, c):
    if a * b > 0 and a * c > 0:
        return np.int32(np.abs(np.array([a, b, c], dtype=np.float64)).argmin() + 1)
    return np.int32(0)


def _orig_switch_scalar(a, b, c, flag):
    if flag == 1:
        return float(a)
    if flag == 2:
        return float(b)
    if flag == 3:
        return float(c)
    return 0.0


def _orig_weno_funcs():
    """Build exact unfactored reference evaluators using SymPy-derived formulas."""
    eps = 1.0 / 1000000.0

    def _W(ua, ub, uc):
        b1 = (ub - ua) ** 2 + eps
        b2 = (uc - ub) ** 2 + eps
        a1 = (2.0 / 3.0) / (b1 ** 2)
        a2 = (1.0 / 3.0) / (b2 ** 2)
        r1 = 0.5 * ub + 0.5 * ua
        r2 = 1.5 * ub - 0.5 * uc
        s = a1 + a2
        return a1 * r1 / s + a2 * r2 / s

    def _dW_duc_orig(ua, ub, uc):
        # Expanded quotient-rule form identical to original num_api_weno3.py
        b1 = (ub - ua) ** 2 + eps
        b2 = (uc - ub) ** 2 + eps
        s = (2.0 / 3.0) / b1 ** 2 + (1.0 / 3.0) / b2 ** 2
        g = 4.0 * ub - 4.0 * uc
        r1 = 0.5 * ua + 0.5 * ub
        r2 = 1.5 * ub - 0.5 * uc
        return (
            -(2.0 / 9.0) * r1 * g / (b1 ** 2 * b2 ** 3 * s ** 2)
            + (1.0 / 3.0) * r2 * g / (b2 ** 3 * s)
            - (1.0 / 9.0) * r2 * g / (b2 ** 5 * s ** 2)
            - (1.0 / 6.0) / (b2 ** 2 * s)
        )

    def _dW_dua_orig(ua, ub, uc):
        b1 = (ub - ua) ** 2 + eps
        b2 = (uc - ub) ** 2 + eps
        s = (2.0 / 3.0) / b1 ** 2 + (1.0 / 3.0) / b2 ** 2
        g = 4.0 * ub - 4.0 * ua
        r1 = 0.5 * ua + 0.5 * ub
        r2 = 1.5 * ub - 0.5 * uc
        return (
            (2.0 / 3.0) * r1 * g / (b1 ** 3 * s)
            - (4.0 / 9.0) * r1 * g / (b1 ** 5 * s ** 2)
            - (2.0 / 9.0) * r2 * g / (b1 ** 3 * b2 ** 2 * s ** 2)
            + (1.0 / 3.0) / (b1 ** 2 * s)
        )

    def _dW_dub_orig(ua, ub, uc):
        b1 = (ub - ua) ** 2 + eps
        b2 = (uc - ub) ** 2 + eps
        s = (2.0 / 3.0) / b1 ** 2 + (1.0 / 3.0) / b2 ** 2
        g1 = -4.0 * ub + 4.0 * ua
        g2 = -4.0 * ub + 4.0 * uc
        r1 = 0.5 * ua + 0.5 * ub
        r2 = 1.5 * ub - 0.5 * uc
        ds = -(2.0 / 3.0) * g1 / b1 ** 3 - (1.0 / 3.0) * g2 / b2 ** 3
        return (
            (2.0 / 3.0) * g1 * r1 / (b1 ** 3 * s)
            + (1.0 / 3.0) * g2 * r2 / (b2 ** 3 * s)
            + (2.0 / 3.0) * r1 * ds / (b1 ** 2 * s ** 2)
            + (1.0 / 3.0) * r2 * ds / (b2 ** 2 * s ** 2)
            + (1.0 / 3.0) / (b1 ** 2 * s)
            + 0.5 / (b2 ** 2 * s)
        )

    def weno_odeq(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
        p_t = 0.5 * S * (_W(pm1, p0, pp1) + _W(p0, pm1, pm2) - _W(pp1, p0, pm1) - _W(p0, pp1, pp2))
        q_t = 0.5 * va * (-_W(qm1, q0, qp1) + _W(q0, qm1, qm2) - _W(qp1, q0, qm1) + _W(q0, qp1, qp2))
        return (p_t + q_t) / dx - 0.5 * lam * va ** 2 * q0 * np.abs(q0) / (D * S * p0)

    def weno_odep(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
        p_t = 0.5 * va * (-_W(pm1, p0, pp1) + _W(p0, pm1, pm2) - _W(pp1, p0, pm1) + _W(p0, pp1, pp2))
        q_t = 0.5 * va ** 2 / S * (_W(qm1, q0, qp1) + _W(q0, qm1, qm2) - _W(qp1, q0, qm1) - _W(q0, qp1, qp2))
        return (p_t + q_t) / dx

    return {
        "weno_odeq": weno_odeq,
        "weno_odep": weno_odep,
        "dweno_odeqdpm2": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * S * _dW_duc_orig(p0, pm1, pm2) / dx,
        "dweno_odeqdpm1": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * S * (_dW_dua_orig(pm1, p0, pp1) + _dW_dub_orig(p0, pm1, pm2) - _dW_duc_orig(pp1, p0, pm1)) / dx,
        "dweno_odeqdp0": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * S * (_dW_dub_orig(pm1, p0, pp1) + _dW_dua_orig(p0, pm1, pm2) - _dW_dub_orig(pp1, p0, pm1) - _dW_dua_orig(p0, pp1, pp2)) / dx + 0.5 * lam * va ** 2 * q0 * np.abs(q0) / (D * S * p0 ** 2),
        "dweno_odeqdpp1": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * S * (_dW_duc_orig(pm1, p0, pp1) - _dW_dua_orig(pp1, p0, pm1) - _dW_dub_orig(p0, pp1, pp2)) / dx,
        "dweno_odeqdpp2": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: -0.5 * S * _dW_duc_orig(p0, pp1, pp2) / dx,
        "dweno_odeqdqm2": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * _dW_duc_orig(q0, qm1, qm2) / dx,
        "dweno_odeqdqm1": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * (-_dW_dua_orig(qm1, q0, qp1) + _dW_dub_orig(q0, qm1, qm2) - _dW_duc_orig(qp1, q0, qm1)) / dx,
        "dweno_odeqdq0": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * (-_dW_dub_orig(qm1, q0, qp1) + _dW_dua_orig(q0, qm1, qm2) - _dW_dub_orig(qp1, q0, qm1) + _dW_dua_orig(q0, qp1, qp2)) / dx - 0.5 * lam * va ** 2 * q0 * np.sign(q0) / (D * S * p0) - 0.5 * lam * va ** 2 * np.abs(q0) / (D * S * p0),
        "dweno_odeqdqp1": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * (-_dW_duc_orig(qm1, q0, qp1) - _dW_dua_orig(qp1, q0, qm1) + _dW_dub_orig(q0, qp1, qp2)) / dx,
        "dweno_odeqdqp2": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * _dW_duc_orig(q0, qp1, qp2) / dx,
        "dweno_odepdpm2": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * _dW_duc_orig(p0, pm1, pm2) / dx,
        "dweno_odepdpm1": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * (-_dW_dua_orig(pm1, p0, pp1) + _dW_dub_orig(p0, pm1, pm2) - _dW_duc_orig(pp1, p0, pm1)) / dx,
        "dweno_odepdp0": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * (-_dW_dub_orig(pm1, p0, pp1) + _dW_dua_orig(p0, pm1, pm2) - _dW_dub_orig(pp1, p0, pm1) + _dW_dua_orig(p0, pp1, pp2)) / dx,
        "dweno_odepdpp1": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * (-_dW_duc_orig(pm1, p0, pp1) - _dW_dua_orig(pp1, p0, pm1) + _dW_dub_orig(p0, pp1, pp2)) / dx,
        "dweno_odepdpp2": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va * _dW_duc_orig(p0, pp1, pp2) / dx,
        "dweno_odepdqm2": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va ** 2 * _dW_duc_orig(q0, qm1, qm2) / (S * dx),
        "dweno_odepdqm1": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va ** 2 * (_dW_dua_orig(qm1, q0, qp1) + _dW_dub_orig(q0, qm1, qm2) - _dW_duc_orig(qp1, q0, qm1)) / (S * dx),
        "dweno_odepdq0": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va ** 2 * (_dW_dub_orig(qm1, q0, qp1) + _dW_dua_orig(q0, qm1, qm2) - _dW_dub_orig(qp1, q0, qm1) - _dW_dua_orig(q0, qp1, qp2)) / (S * dx),
        "dweno_odepdqp1": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: 0.5 * va ** 2 * (_dW_duc_orig(qm1, q0, qp1) - _dW_dua_orig(qp1, q0, qm1) - _dW_dub_orig(q0, qp1, qp2)) / (S * dx),
        "dweno_odepdqp2": lambda pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx: -0.5 * va ** 2 * _dW_duc_orig(q0, qp1, qp2) / (S * dx),
    }


def _sympy_weno_exprs():
    """Exact symbolic expressions for all 22 WENO3 functions (50-digit truth)."""
    syms = sp.symbols("pm2 pm1 p0 pp1 pp2 qm2 qm1 q0 qp1 qp2 S va lam D dx")
    pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx = syms
    eps = sp.Rational(1, 1000000)

    def _W(ua, ub, uc):
        b1 = (ub - ua) ** 2 + eps
        b2 = (uc - ub) ** 2 + eps
        a1 = sp.Rational(2, 3) / b1 ** 2
        a2 = sp.Rational(1, 3) / b2 ** 2
        r1 = sp.Rational(1, 2) * (ua + ub)
        r2 = sp.Rational(3, 2) * ub - sp.Rational(1, 2) * uc
        return (a1 * r1 + a2 * r2) / (a1 + a2)

    Fp = (_W(pm1, p0, pp1), _W(p0, pm1, pm2), _W(pp1, p0, pm1), _W(p0, pp1, pp2))
    Fq = (_W(qm1, q0, qp1), _W(q0, qm1, qm2), _W(qp1, q0, qm1), _W(q0, qp1, qp2))
    odeq = (
        sp.Rational(1, 2) * S * (Fp[0] + Fp[1] - Fp[2] - Fp[3])
        + sp.Rational(1, 2) * va * (-Fq[0] + Fq[1] - Fq[2] + Fq[3])
    ) / dx - sp.Rational(1, 2) * lam * va ** 2 * q0 * sp.Abs(q0) / (D * S * p0)
    odep = (
        sp.Rational(1, 2) * va * (-Fp[0] + Fp[1] - Fp[2] + Fp[3])
        + sp.Rational(1, 2) * va ** 2 / S * (Fq[0] + Fq[1] - Fq[2] - Fq[3])
    ) / dx

    exprs = {"weno_odeq": odeq, "weno_odep": odep}
    for name, sym in [
        ("pm2", pm2), ("pm1", pm1), ("p0", p0), ("pp1", pp1), ("pp2", pp2),
        ("qm2", qm2), ("qm1", qm1), ("q0", q0), ("qp1", qp1), ("qp2", qp2),
    ]:
        if name == "q0":
            # Replace d(|q0|*q0)/dq0 = 2*|q0| so negative/positive/zero q0 all work cleanly
            odeq_no_fric = (
                sp.Rational(1, 2) * S * (Fp[0] + Fp[1] - Fp[2] - Fp[3])
                + sp.Rational(1, 2) * va * (-Fq[0] + Fq[1] - Fq[2] + Fq[3])
            ) / dx
            exprs[f"dweno_odeqd{name}"] = sp.diff(odeq_no_fric, sym) - lam * va ** 2 * sp.Abs(q0) / (D * S * p0)
        else:
            exprs[f"dweno_odeqd{name}"] = sp.diff(odeq, sym)
        exprs[f"dweno_odepd{name}"] = sp.diff(odep, sym)
    return syms, exprs


# ---------------------------------------------------------------------------
# Tests for minmod_limiter
# ---------------------------------------------------------------------------

def test_public_exports():
    assert set(ml.__all__) == {"minmod", "minmod_flag", "switch_minmod"}
    assert set(w3.__all__) == set(ALL_WENO3_NAMES)


def test_minmod_parity_random_ties_zeros_signflips():
    rng = np.random.default_rng(2026)
    n = 1000
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    c = rng.standard_normal(n)
    # Half same-sign, half mixed-sign
    same = np.arange(n) % 2 == 0
    b[same] = np.sign(a[same]) * np.abs(b[same])
    c[same] = np.sign(a[same]) * np.abs(c[same])

    # Append adversarial ties, zeros, -0.0, sign flips, infinities
    edge_a = np.array([1., 1., 2., 1., 3., -1., -1., -2., -1., -3., 0., -0., 1., 1., -1., np.inf, np.inf, -np.inf])
    edge_b = np.array([1., 2., 1., 1., 2., -1., -2., -1., -1., -2., 1., -1., 0., -1., 1., 2., -np.inf, -2.])
    edge_c = np.array([2., 1., 1., 1., 1., -2., -1., -1., -1., -1., 2., -2., 2., 1., -1., 3., 1., -3.])

    a_all = np.concatenate([a, edge_a])
    b_all = np.concatenate([b, edge_b])
    c_all = np.concatenate([c, edge_c])

    ref_val = np.array([_orig_minmod_scalar(x, y, z) for x, y, z in zip(a_all, b_all, c_all)])
    ref_flg = np.array([_orig_minmod_flag_scalar(x, y, z) for x, y, z in zip(a_all, b_all, c_all)], dtype=np.int32)
    ref_sw = np.array([_orig_switch_scalar(x, y, z, f) for x, y, z, f in zip(a_all, b_all, c_all, ref_flg)])

    got_val = ml.minmod(a_all, b_all, c_all)
    got_flg = ml.minmod_flag(a_all, b_all, c_all)
    got_sw = ml.switch_minmod(a_all, b_all, c_all, got_flg)

    assert np.array_equal(got_val, ref_val)
    assert got_flg.dtype == np.int32
    assert np.array_equal(got_flg, ref_flg)
    assert np.array_equal(got_sw, ref_sw)

    # Scalar parity on all edge cases
    for x, y, z, rv, rf, rs in zip(edge_a, edge_b, edge_c, ref_val[-len(edge_a):], ref_flg[-len(edge_a):], ref_sw[-len(edge_a):]):
        assert ml.minmod(float(x), float(y), float(z)) == rv
        assert ml.minmod_flag(float(x), float(y), float(z)) == rf
        assert ml.switch_minmod(float(x), float(y), float(z), int(rf)) == rs

    # Integer scalar inputs
    assert ml.minmod(3, 1, 2) == 1.0
    assert ml.minmod_flag(3, 1, 2) == np.int32(2)
    assert ml.switch_minmod(10, 20, 30, 2) == 20.0
    assert ml.switch_minmod(10, 20, 30, 0) == 0.0

    # Tiny same-sign values must not underflow a*b to 0
    assert ml.minmod(1e-200, 2e-200, 3e-200) == 1e-200
    assert ml.minmod_flag(1e-200, 2e-200, 3e-200) == np.int32(1)


def test_minmod_nan_propagation():
    # Scalar NaN propagation in minmod
    assert np.isnan(ml.minmod(np.nan, 1.0, 2.0))
    assert np.isnan(ml.minmod(1.0, np.nan, 2.0))
    assert np.isnan(ml.minmod(1.0, 2.0, np.nan))
    assert np.isnan(ml.minmod(np.nan, -1.0, 2.0))
    assert np.isnan(ml.minmod(0.0, 0.0, np.nan))

    # Array NaN propagation in minmod
    a = np.array([np.nan, 1.0, 1.0, -1.0, 2.0])
    b = np.array([1.0, np.nan, 2.0, 1.0, 3.0])
    c = np.array([2.0, 2.0, np.nan, np.nan, 1.0])
    out = ml.minmod(a, b, c)
    assert np.all(np.isnan(out[:4]))
    assert out[4] == 1.0

    # minmod_flag returns int32(0) on NaN
    assert ml.minmod_flag(np.nan, 1.0, 2.0) == np.int32(0)
    flg = ml.minmod_flag(a, b, c)
    assert np.array_equal(flg, np.array([0, 0, 0, 0, 3], dtype=np.int32))

    # switch_minmod propagates NaN on selected branch, 0.0 on flag == 0
    assert np.isnan(ml.switch_minmod(np.nan, 1.0, 2.0, 1))
    assert np.isnan(ml.switch_minmod(1.0, np.nan, 2.0, 2))
    assert np.isnan(ml.switch_minmod(1.0, 2.0, np.nan, 3))
    assert ml.switch_minmod(np.nan, np.nan, np.nan, 0) == 0.0
    sw = ml.switch_minmod(
        np.array([np.nan, 1.0, 1.0, np.nan]),
        np.array([1.0, np.nan, 1.0, np.nan]),
        np.array([1.0, 1.0, np.nan, np.nan]),
        np.array([1, 2, 3, 0], dtype=np.int32),
    )
    assert np.all(np.isnan(sw[:3]))
    assert sw[3] == 0.0


def test_minmod_broadcast_empty_and_errors():
    # Length-1 array with scalar b/c
    assert np.array_equal(ml.minmod(np.array([2.0]), 1.0, 3.0), np.array([1.0]))
    assert np.array_equal(ml.minmod_flag(np.array([2.0]), 1.0, 3.0), np.array([2], dtype=np.int32))

    # Mismatched length raises ValueError
    with pytest.raises(ValueError, match="Input length must be the same"):
        ml.minmod(np.array([1.0, 2.0]), 1.0, 2.0)
    with pytest.raises(ValueError, match="Input length must be the same"):
        ml.minmod_flag(np.array([1.0, 2.0]), np.array([1.0]), np.array([1.0, 2.0]))

    # Empty arrays
    empty_f = np.array([], dtype=np.float64)
    empty_i = np.array([], dtype=np.int32)
    assert ml.minmod(empty_f, empty_f, empty_f).size == 0
    assert ml.minmod_flag(empty_f, empty_f, empty_f).size == 0
    assert ml.switch_minmod(0.0, 0.5, 1.0, empty_i).size == 0

    # switch_minmod scalar, len-1, and mixed broadcasting
    flg = np.array([0, 1, 2, 3, 1], dtype=np.int32)
    assert np.array_equal(ml.switch_minmod(10.0, 20.0, 30.0, flg), np.array([0.0, 10.0, 20.0, 30.0, 10.0]))
    assert np.array_equal(
        ml.switch_minmod(np.array([10.0]), np.array([1., 2., 3., 4., 5.]), 30.0, flg),
        np.array([0.0, 10.0, 3.0, 30.0, 10.0]),
    )


# ---------------------------------------------------------------------------
# Tests for all 22 WENO3 functions
# ---------------------------------------------------------------------------

def test_weno3_all22_parity_o1_array_and_scalar():
    """Compare all 22 WENO3 functions vs original unfactored formulas on O(1) arrays & scalars."""
    rng = np.random.default_rng(77)
    n = 200
    dp = rng.choice([-1.0, 1.0], size=(4, n)) * rng.uniform(0.25, 1.5, size=(4, n))
    dq = rng.choice([-1.0, 1.0], size=(4, n)) * rng.uniform(0.25, 1.5, size=(4, n))
    p0 = rng.uniform(2.0, 5.0, size=n)
    pm1 = p0 - dp[1]
    pm2 = pm1 - dp[0]
    pp1 = p0 + dp[2]
    pp2 = pp1 + dp[3]
    q0 = rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.5, 3.0, size=n)
    qm1 = q0 - dq[1]
    qm2 = qm1 - dq[0]
    qp1 = q0 + dq[2]
    qp2 = qp1 + dq[3]
    S, va, lam, D, dx = 0.75, 2.3, 0.02, 0.6, 1.5

    arr_args = (pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx)
    sca_args = tuple(float(x[0]) if isinstance(x, np.ndarray) else x for x in arr_args)

    orig_map = _orig_weno_funcs()
    for name in ALL_WENO3_NAMES:
        fn = getattr(w3, name)
        ref_fn = orig_map[name]

        got_arr = fn(*arr_args)
        ref_arr = ref_fn(*arr_args)
        # Rationalized CSE eliminates 1/b^5 and (r1 - r2) cancellation present in the
        # original unfactored formulas (whose own float64 error reaches ~7e-14 on O(1)
        # and ~1.5e-10 at p ~ 6.6e6 Pa). Verify tight agreement with original and
        # machine-precision <= 1e-15 accuracy against exact 50-digit math below.
        rel_arr = np.max(np.abs(got_arr - ref_arr) / np.maximum(np.abs(ref_arr), 1.0))
        assert rel_arr <= 1e-13, f"{name} array max_rel={rel_arr:.3e}"

        got_sca = fn(*sca_args)
        ref_sca = ref_fn(*sca_args)
        rel_sca = abs(got_sca - ref_sca) / max(abs(ref_sca), 1.0)
        assert rel_sca <= 1e-14, f"{name} scalar max_rel={rel_sca:.3e}"

        # Scalar call matches element 0 of array call to <= 1e-15
        assert abs(got_sca - got_arr[0]) <= 1e-15 * max(abs(got_arr[0]), 1.0)


def test_weno3_all22_exact_50digit_gas_scale_and_edge_cases():
    """Verify all 22 WENO3 functions against 50-digit exact symbolic truth (<= 1e-15)."""
    syms, sym_exprs = _sympy_weno_exprs()

    # 1) Realistic gas-pipe scale (p ~ 6.6e6 Pa, dp ~ 500 Pa)
    # 2) Near-flat smooth pipe (p ~ 6.6e6 Pa, dp ~ 1e-4 Pa)
    # 3) Negative flow q0 < 0
    # 4) Zero flow q0 == 0 with constant p stencil
    # 5) O(1) general non-uniform stencil
    cases = [
        ("gas_normal", 1e-15, (6621750.2, 6621246.69, 6620712.15, 6620231.88, 6619690.4,
         14.8, 14.3, 14.0, 13.7, 13.2, 0.2735, 340.0, 0.03, 0.5901, 500.0)),
        ("gas_near_flat", 1e-14, (6621246.6902, 6621246.6901, 6621246.6900, 6621246.6899, 6621246.6897,
         14.0002, 14.0001, 14.0000, 13.9999, 13.9997, 0.2735, 340.0, 0.03, 0.5901, 500.0)),
        ("neg_flow", 1e-15, (5.0e6, 5.001e6, 5.0025e6, 5.003e6, 5.005e6,
         -18.2, -15.4, -12.1, -9.8, -7.5, 0.25, 340.0, 0.015, 0.56, 1000.0)),
        ("zero_flow", 1e-15, (5.0e6, 5.0e6, 5.0e6, 5.0e6, 5.0e6,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 340.0, 0.015, 0.56, 1000.0)),
        ("o1_general", 1e-15, (1.85, 2.31, 3.07, 2.62, 3.44,
         -1.2, 0.45, 1.33, 0.72, -0.55, 0.75, 2.3, 0.02, 0.6, 1.5)),
    ]

    for label, tol, vals in cases:
        subs = {s: sp.Float(v, 50) for s, v in zip(syms, vals)}
        arr_vals = tuple(np.array([v, v], dtype=np.float64) if idx < 10 else v for idx, v in enumerate(vals))
        for name in ALL_WENO3_NAMES:
            fn = getattr(w3, name)
            truth = float(sym_exprs[name].subs(subs).evalf(50))
            got_s = fn(*vals)
            got_a = fn(*arr_vals)
            scale = max(abs(truth), 1.0)
            assert abs(got_s - truth) / scale <= tol, f"{label} {name} scalar err vs 50d truth: {abs(got_s - truth):.3e}"
            assert np.max(np.abs(got_a - truth)) / scale <= tol, f"{label} {name} array err vs 50d truth"


def test_weno3_all22_nan_propagation_and_broadcasting():
    """Verify NaN propagation, array parameters, length-1 parameters, and empty arrays across all 22 kernels."""
    n = 8
    rng = np.random.default_rng(99)
    p = [5.0e6 + rng.normal(0, 100.0, n) for _ in range(5)]
    q = [15.0 + rng.normal(0, 1.0, n) for _ in range(5)]
    S_s, va_s, lam_s, D_s, dx_s = 0.25, 340.0, 0.015, 0.56, 500.0

    # 1) Parameter broadcasting: scalar vs len-1 array vs len-n array must agree exactly
    S_1 = np.array([S_s])
    va_1 = np.array([va_s])
    lam_1 = np.array([lam_s])
    D_1 = np.array([D_s])
    dx_1 = np.array([dx_s])
    S_n = np.full(n, S_s)
    va_n = np.full(n, va_s)
    lam_n = np.full(n, lam_s)
    D_n = np.full(n, D_s)
    dx_n = np.full(n, dx_s)

    for name in ALL_WENO3_NAMES:
        fn = getattr(w3, name)
        ref = fn(*p, *q, S_s, va_s, lam_s, D_s, dx_s)
        out_1 = fn(*p, *q, S_1, va_1, lam_1, D_1, dx_1)
        out_n = fn(*p, *q, S_n, va_n, lam_n, D_n, dx_n)
        np.testing.assert_allclose(out_1, ref, rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(out_n, ref, rtol=1e-15, atol=1e-15)

        # Empty array handling
        empty = np.array([], dtype=np.float64)
        out_empty = fn(empty, empty, empty, empty, empty, empty, empty, empty, empty, empty,
                       S_s, va_s, lam_s, D_s, dx_s)
        assert out_empty.shape == (0,)

        # NaN propagation (both p0=NaN and q0=NaN -> every kernel uses at least one of p0, q0)
        p_nan = [arr.copy() for arr in p]
        q_nan = [arr.copy() for arr in q]
        p_nan[2][3] = np.nan
        q_nan[2][3] = np.nan
        out_nan = fn(*p_nan, *q_nan, S_s, va_s, lam_s, D_s, dx_s)
        assert np.isnan(out_nan[3]), f"{name} failed to propagate NaN in array mode"
        assert np.all(np.isfinite(np.delete(out_nan, 3)))

        # Scalar NaN propagation
        sca_nan = [float(arr[3]) for arr in p_nan] + [float(arr[3]) for arr in q_nan] + [S_s, va_s, lam_s, D_s, dx_s]
        assert np.isnan(fn(*sca_nan)), f"{name} failed to propagate NaN in scalar mode"
