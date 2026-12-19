import numpy as np
from numba import njit

__all__ = [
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

_EPS = 1e-6


# ---------------------------------------------------------------------------
# Factored 1-D WENO3 stencil kernels (scalar float64, common subexpressions
# shared across faces; rationalized weight form eliminates 1/b^5 overflow and
# base-pressure cancellation).
#
# For the 3-point WENO3 reconstruction W(ua, ub, uc) with linear weights (2/3, 1/3):
#   d1 = ub - ua,  d2 = uc - ub,  b1 = d1^2 + eps,  b2 = d2^2 + eps
#   q1 = b1^2,     q2 = b2^2,     D  = 2*q2 + q1
#   W  = 0.5*(ua + ub) + (q1 / D) * 0.5*(d1 - d2)
#
# On a 5-point stencil (um2, um1, u0, up1, up2):
#   F_Lp = W(um1, u0,  up1),  F_Lm = W(u0,  um1, um2)
#   F_Rm = W(up1, u0,  um1),  F_Rp = W(u0,  up1, up2)
#   S_u  = (F_Lp + F_Lm) - (F_Rm + F_Rp) = -(d1 + d2) + c_Lp + c_Lm - c_Rm - c_Rp
#   A_u  = (F_Lm - F_Lp) + (F_Rp - F_Rm) = (c_Lm - c_Lp) + (c_Rp - c_Rm)
# ---------------------------------------------------------------------------

@njit(inline='always', error_model='numpy')
def _flux_sum_1(um2, um1, u0, up1, up2):
    d0 = um1 - um2
    d1 = u0 - um1
    d2 = up1 - u0
    d3 = up2 - up1
    b0 = d0 * d0 + _EPS
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    b3 = d3 * d3 + _EPS
    q0 = b0 * b0
    q1 = b1 * b1
    q2 = b2 * b2
    q3 = b3 * b3
    c_Lp_m_Rm = (q1 / (2.0 * q2 + q1) - q2 / (2.0 * q1 + q2)) * (0.5 * (d1 - d2))
    c_Lm = (q1 / (2.0 * q0 + q1)) * (0.5 * (d0 - d1))
    c_Rp = (q2 / (2.0 * q3 + q2)) * (0.5 * (d2 - d3))
    return -(d1 + d2) + c_Lp_m_Rm + c_Lm - c_Rp


@njit(inline='always', error_model='numpy')
def _flux_asym_1(um2, um1, u0, up1, up2):
    d0 = um1 - um2
    d1 = u0 - um1
    d2 = up1 - u0
    d3 = up2 - up1
    b0 = d0 * d0 + _EPS
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    b3 = d3 * d3 + _EPS
    q0 = b0 * b0
    q1 = b1 * b1
    q2 = b2 * b2
    q3 = b3 * b3
    c_Lp_p_Rm = (q1 / (2.0 * q2 + q1) + q2 / (2.0 * q1 + q2)) * (0.5 * (d1 - d2))
    c_Lm = (q1 / (2.0 * q0 + q1)) * (0.5 * (d0 - d1))
    c_Rp = (q2 / (2.0 * q3 + q2)) * (0.5 * (d2 - d3))
    return c_Lm + c_Rp - c_Lp_p_Rm


@njit(inline='always', error_model='numpy')
def _d_um2_1(um2, um1, u0):
    d1 = um1 - u0
    d2 = um2 - um1
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    q1 = b1 * b1
    q2 = b2 * b2
    inv_D = 1.0 / (2.0 * q2 + q1)
    return -q1 * (0.5 + 4.0 * b2 * d2 * (d1 - d2) * inv_D) * inv_D


@njit(inline='always', error_model='numpy')
def _d_up2_1(u0, up1, up2):
    d1 = up1 - u0
    d2 = up2 - up1
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    q1 = b1 * b1
    q2 = b2 * b2
    inv_D = 1.0 / (2.0 * q2 + q1)
    return -q1 * (0.5 + 4.0 * b2 * d2 * (d1 - d2) * inv_D) * inv_D


@njit(inline='always', error_model='numpy')
def _dS_um1_1(um2, um1, u0, up1):
    d0 = um1 - um2
    d1 = u0 - um1
    d2 = up1 - u0
    b0 = d0 * d0 + _EPS
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    q0 = b0 * b0
    q1 = b1 * b1
    q2 = b2 * b2
    inv_Lp = 1.0 / (2.0 * q2 + q1)
    inv_Lm = 1.0 / (2.0 * q0 + q1)
    inv_Rm = 1.0 / (2.0 * q1 + q2)
    t_b1 = 4.0 * b1 * d1 * (d1 - d2)
    t_Lp = q2 * (1.0 - t_b1 * inv_Lp) * inv_Lp
    t_Lm = 0.5 + (q1 - 4.0 * (b1 * q0 * d1 + b0 * q1 * d0) * (d0 - d1) * inv_Lm) * inv_Lm
    t_Rm = -q2 * (0.5 - t_b1 * inv_Rm) * inv_Rm
    return t_Lp + t_Lm - t_Rm


@njit(inline='always', error_model='numpy')
def _dA_um1_1(um2, um1, u0, up1):
    d0 = um1 - um2
    d1 = u0 - um1
    d2 = up1 - u0
    b0 = d0 * d0 + _EPS
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    q0 = b0 * b0
    q1 = b1 * b1
    q2 = b2 * b2
    inv_Lp = 1.0 / (2.0 * q2 + q1)
    inv_Lm = 1.0 / (2.0 * q0 + q1)
    inv_Rm = 1.0 / (2.0 * q1 + q2)
    t_b1 = 4.0 * b1 * d1 * (d1 - d2)
    t_Lp = q2 * (1.0 - t_b1 * inv_Lp) * inv_Lp
    t_Lm = 0.5 + (q1 - 4.0 * (b1 * q0 * d1 + b0 * q1 * d0) * (d0 - d1) * inv_Lm) * inv_Lm
    t_Rm = -q2 * (0.5 - t_b1 * inv_Rm) * inv_Rm
    return -t_Lp + t_Lm - t_Rm


@njit(inline='always', error_model='numpy')
def _dS_up1_1(um1, u0, up1, up2):
    d1 = u0 - um1
    d2 = up1 - u0
    d3 = up2 - up1
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    b3 = d3 * d3 + _EPS
    q1 = b1 * b1
    q2 = b2 * b2
    q3 = b3 * b3
    inv_Lp = 1.0 / (2.0 * q2 + q1)
    inv_Rm = 1.0 / (2.0 * q1 + q2)
    inv_Rp = 1.0 / (2.0 * q3 + q2)
    t_b2 = 4.0 * b2 * d2 * (d1 - d2)
    t_Lp = -q1 * (0.5 + t_b2 * inv_Lp) * inv_Lp
    t_Rm = q1 * (1.0 + t_b2 * inv_Rm) * inv_Rm
    t_Rp = 0.5 + (q2 + 4.0 * (b2 * q3 * d2 + b3 * q2 * d3) * (d2 - d3) * inv_Rp) * inv_Rp
    return t_Lp - t_Rm - t_Rp


@njit(inline='always', error_model='numpy')
def _dA_up1_1(um1, u0, up1, up2):
    d1 = u0 - um1
    d2 = up1 - u0
    d3 = up2 - up1
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    b3 = d3 * d3 + _EPS
    q1 = b1 * b1
    q2 = b2 * b2
    q3 = b3 * b3
    inv_Lp = 1.0 / (2.0 * q2 + q1)
    inv_Rm = 1.0 / (2.0 * q1 + q2)
    inv_Rp = 1.0 / (2.0 * q3 + q2)
    t_b2 = 4.0 * b2 * d2 * (d1 - d2)
    t_Lp = -q1 * (0.5 + t_b2 * inv_Lp) * inv_Lp
    t_Rm = q1 * (1.0 + t_b2 * inv_Rm) * inv_Rm
    t_Rp = 0.5 + (q2 + 4.0 * (b2 * q3 * d2 + b3 * q2 * d3) * (d2 - d3) * inv_Rp) * inv_Rp
    return -t_Lp - t_Rm + t_Rp


@njit(inline='always', error_model='numpy')
def _dS_u0_1(um2, um1, u0, up1, up2):
    d0 = um1 - um2
    d1 = u0 - um1
    d2 = up1 - u0
    d3 = up2 - up1
    b0 = d0 * d0 + _EPS
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    b3 = d3 * d3 + _EPS
    q0 = b0 * b0
    q1 = b1 * b1
    q2 = b2 * b2
    q3 = b3 * b3
    inv_Lp = 1.0 / (2.0 * q2 + q1)
    inv_Lm = 1.0 / (2.0 * q0 + q1)
    inv_Rm = 1.0 / (2.0 * q1 + q2)
    inv_Rp = 1.0 / (2.0 * q3 + q2)
    t_sh = 4.0 * (b1 * q2 * d1 + b2 * q1 * d2) * (d1 - d2)
    dLp_m_dRm = (q1 + t_sh * inv_Lp) * inv_Lp - (q2 - t_sh * inv_Rm) * inv_Rm
    dLm = q0 * (1.0 + 4.0 * b1 * d1 * (d0 - d1) * inv_Lm) * inv_Lm
    dRp = q3 * (1.0 - 4.0 * b2 * d2 * (d2 - d3) * inv_Rp) * inv_Rp
    return dLp_m_dRm + (dLm - dRp)


@njit(inline='always', error_model='numpy')
def _dA_u0_1(um2, um1, u0, up1, up2):
    d0 = um1 - um2
    d1 = u0 - um1
    d2 = up1 - u0
    d3 = up2 - up1
    b0 = d0 * d0 + _EPS
    b1 = d1 * d1 + _EPS
    b2 = d2 * d2 + _EPS
    b3 = d3 * d3 + _EPS
    q0 = b0 * b0
    q1 = b1 * b1
    q2 = b2 * b2
    q3 = b3 * b3
    inv_Lp = 1.0 / (2.0 * q2 + q1)
    inv_Lm = 1.0 / (2.0 * q0 + q1)
    inv_Rm = 1.0 / (2.0 * q1 + q2)
    inv_Rp = 1.0 / (2.0 * q3 + q2)
    t_sh = 4.0 * (b1 * q2 * d1 + b2 * q1 * d2) * (d1 - d2)
    dLp_p_dRm = 1.0 + (q1 + t_sh * inv_Lp) * inv_Lp + (q2 - t_sh * inv_Rm) * inv_Rm
    dLm = q0 * (1.0 + 4.0 * b1 * d1 * (d0 - d1) * inv_Lm) * inv_Lm
    dRp = q3 * (1.0 - 4.0 * b2 * d2 * (d2 - d3) * inv_Rp) * inv_Rp
    return (dLm + dRp) - dLp_p_dRm


# ---------------------------------------------------------------------------
# Shared compiled scalar / 1-D array evaluators (compiled once, reused across
# all 20 derivative entry points for minimal cold-compile latency).
# ---------------------------------------------------------------------------

@njit(cache=True, error_model='numpy')
def _eval_d_um2(um2, um1, u0, coeff):
    if isinstance(u0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return coeff * _d_um2_1(float(um2), float(um1), float(u0))
    n = len(u0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if isinstance(coeff, (np.int32, np.int64, np.float64, np.float32, int, float)):
        c = float(coeff)
        for i in range(n):
            out[i] = c * _d_um2_1(um2[i], um1[i], u0[i])
        return out
    if len(coeff) == 1:
        c = float(coeff[0])
        for i in range(n):
            out[i] = c * _d_um2_1(um2[i], um1[i], u0[i])
        return out
    for i in range(n):
        out[i] = float(coeff[i]) * _d_um2_1(um2[i], um1[i], u0[i])
    return out


@njit(cache=True, error_model='numpy')
def _eval_d_up2(u0, up1, up2, coeff):
    if isinstance(u0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return coeff * _d_up2_1(float(u0), float(up1), float(up2))
    n = len(u0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if isinstance(coeff, (np.int32, np.int64, np.float64, np.float32, int, float)):
        c = float(coeff)
        for i in range(n):
            out[i] = c * _d_up2_1(u0[i], up1[i], up2[i])
        return out
    if len(coeff) == 1:
        c = float(coeff[0])
        for i in range(n):
            out[i] = c * _d_up2_1(u0[i], up1[i], up2[i])
        return out
    for i in range(n):
        out[i] = float(coeff[i]) * _d_up2_1(u0[i], up1[i], up2[i])
    return out


@njit(cache=True, error_model='numpy')
def _eval_dS_um1(um2, um1, u0, up1, coeff):
    if isinstance(u0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return coeff * _dS_um1_1(float(um2), float(um1), float(u0), float(up1))
    n = len(u0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if isinstance(coeff, (np.int32, np.int64, np.float64, np.float32, int, float)):
        c = float(coeff)
        for i in range(n):
            out[i] = c * _dS_um1_1(um2[i], um1[i], u0[i], up1[i])
        return out
    if len(coeff) == 1:
        c = float(coeff[0])
        for i in range(n):
            out[i] = c * _dS_um1_1(um2[i], um1[i], u0[i], up1[i])
        return out
    for i in range(n):
        out[i] = float(coeff[i]) * _dS_um1_1(um2[i], um1[i], u0[i], up1[i])
    return out


@njit(cache=True, error_model='numpy')
def _eval_dA_um1(um2, um1, u0, up1, coeff):
    if isinstance(u0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return coeff * _dA_um1_1(float(um2), float(um1), float(u0), float(up1))
    n = len(u0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if isinstance(coeff, (np.int32, np.int64, np.float64, np.float32, int, float)):
        c = float(coeff)
        for i in range(n):
            out[i] = c * _dA_um1_1(um2[i], um1[i], u0[i], up1[i])
        return out
    if len(coeff) == 1:
        c = float(coeff[0])
        for i in range(n):
            out[i] = c * _dA_um1_1(um2[i], um1[i], u0[i], up1[i])
        return out
    for i in range(n):
        out[i] = float(coeff[i]) * _dA_um1_1(um2[i], um1[i], u0[i], up1[i])
    return out


@njit(cache=True, error_model='numpy')
def _eval_dS_up1(um1, u0, up1, up2, coeff):
    if isinstance(u0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return coeff * _dS_up1_1(float(um1), float(u0), float(up1), float(up2))
    n = len(u0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if isinstance(coeff, (np.int32, np.int64, np.float64, np.float32, int, float)):
        c = float(coeff)
        for i in range(n):
            out[i] = c * _dS_up1_1(um1[i], u0[i], up1[i], up2[i])
        return out
    if len(coeff) == 1:
        c = float(coeff[0])
        for i in range(n):
            out[i] = c * _dS_up1_1(um1[i], u0[i], up1[i], up2[i])
        return out
    for i in range(n):
        out[i] = float(coeff[i]) * _dS_up1_1(um1[i], u0[i], up1[i], up2[i])
    return out


@njit(cache=True, error_model='numpy')
def _eval_dA_up1(um1, u0, up1, up2, coeff):
    if isinstance(u0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return coeff * _dA_up1_1(float(um1), float(u0), float(up1), float(up2))
    n = len(u0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if isinstance(coeff, (np.int32, np.int64, np.float64, np.float32, int, float)):
        c = float(coeff)
        for i in range(n):
            out[i] = c * _dA_up1_1(um1[i], u0[i], up1[i], up2[i])
        return out
    if len(coeff) == 1:
        c = float(coeff[0])
        for i in range(n):
            out[i] = c * _dA_up1_1(um1[i], u0[i], up1[i], up2[i])
        return out
    for i in range(n):
        out[i] = float(coeff[i]) * _dA_up1_1(um1[i], u0[i], up1[i], up2[i])
    return out


@njit(cache=True, error_model='numpy')
def _eval_dS_u0(um2, um1, u0, up1, up2, coeff):
    if isinstance(u0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return coeff * _dS_u0_1(float(um2), float(um1), float(u0), float(up1), float(up2))
    n = len(u0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if isinstance(coeff, (np.int32, np.int64, np.float64, np.float32, int, float)):
        c = float(coeff)
        for i in range(n):
            out[i] = c * _dS_u0_1(um2[i], um1[i], u0[i], up1[i], up2[i])
        return out
    if len(coeff) == 1:
        c = float(coeff[0])
        for i in range(n):
            out[i] = c * _dS_u0_1(um2[i], um1[i], u0[i], up1[i], up2[i])
        return out
    for i in range(n):
        out[i] = float(coeff[i]) * _dS_u0_1(um2[i], um1[i], u0[i], up1[i], up2[i])
    return out


@njit(cache=True, error_model='numpy')
def _eval_dA_u0(um2, um1, u0, up1, up2, coeff):
    if isinstance(u0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return coeff * _dA_u0_1(float(um2), float(um1), float(u0), float(up1), float(up2))
    n = len(u0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if isinstance(coeff, (np.int32, np.int64, np.float64, np.float32, int, float)):
        c = float(coeff)
        for i in range(n):
            out[i] = c * _dA_u0_1(um2[i], um1[i], u0[i], up1[i], up2[i])
        return out
    if len(coeff) == 1:
        c = float(coeff[0])
        for i in range(n):
            out[i] = c * _dA_u0_1(um2[i], um1[i], u0[i], up1[i], up2[i])
        return out
    for i in range(n):
        out[i] = float(coeff[i]) * _dA_u0_1(um2[i], um1[i], u0[i], up1[i], up2[i])
    return out


# ---------------------------------------------------------------------------
# Public 22 WENO3 kernels
# ---------------------------------------------------------------------------

@njit(cache=True, error_model='numpy')
def weno_odeq(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    c_p = 0.5 * S / dx
    c_q = 0.5 * va / dx
    c_f = 0.5 * lam * va * va / (D * S)
    if isinstance(p0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        qf = float(q0)
        return (
            c_p * _flux_sum_1(float(pm2), float(pm1), float(p0), float(pp1), float(pp2))
            + c_q * _flux_asym_1(float(qm2), float(qm1), qf, float(qp1), float(qp2))
            - c_f * qf * abs(qf) / float(p0)
        )
    n = len(p0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if (isinstance(c_p, (np.int32, np.int64, np.float64, np.float32, int, float))
            and isinstance(c_q, (np.int32, np.int64, np.float64, np.float32, int, float))
            and isinstance(c_f, (np.int32, np.int64, np.float64, np.float32, int, float))):
        cp = float(c_p)
        cq = float(c_q)
        cf = float(c_f)
        for i in range(n):
            qi = q0[i]
            out[i] = (
                cp * _flux_sum_1(pm2[i], pm1[i], p0[i], pp1[i], pp2[i])
                + cq * _flux_asym_1(qm2[i], qm1[i], qi, qp1[i], qp2[i])
                - cf * qi * abs(qi) / p0[i]
            )
        return out
    p_s = np.empty(n, dtype=np.float64)
    q_a = np.empty(n, dtype=np.float64)
    for i in range(n):
        p_s[i] = _flux_sum_1(pm2[i], pm1[i], p0[i], pp1[i], pp2[i])
        q_a[i] = _flux_asym_1(qm2[i], qm1[i], q0[i], qp1[i], qp2[i])
    return c_p * p_s + c_q * q_a - c_f * q0 * np.abs(q0) / p0


@njit(cache=True, error_model='numpy')
def weno_odep(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    c_p = 0.5 * va / dx
    c_q = 0.5 * va * va / (S * dx)
    if isinstance(p0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return (
            c_p * _flux_asym_1(float(pm2), float(pm1), float(p0), float(pp1), float(pp2))
            + c_q * _flux_sum_1(float(qm2), float(qm1), float(q0), float(qp1), float(qp2))
        )
    n = len(p0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if (isinstance(c_p, (np.int32, np.int64, np.float64, np.float32, int, float))
            and isinstance(c_q, (np.int32, np.int64, np.float64, np.float32, int, float))):
        cp = float(c_p)
        cq = float(c_q)
        for i in range(n):
            out[i] = (
                cp * _flux_asym_1(pm2[i], pm1[i], p0[i], pp1[i], pp2[i])
                + cq * _flux_sum_1(qm2[i], qm1[i], q0[i], qp1[i], qp2[i])
            )
        return out
    p_a = np.empty(n, dtype=np.float64)
    q_s = np.empty(n, dtype=np.float64)
    for i in range(n):
        p_a[i] = _flux_asym_1(pm2[i], pm1[i], p0[i], pp1[i], pp2[i])
        q_s[i] = _flux_sum_1(qm2[i], qm1[i], q0[i], qp1[i], qp2[i])
    return c_p * p_a + c_q * q_s


@njit(cache=True, error_model='numpy')
def dweno_odeqdqp2(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_d_up2(q0, qp1, qp2, 0.5 * va / dx)


@njit(cache=True, error_model='numpy')
def dweno_odeqdp0(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    c_p = 0.5 * S / dx
    c_f = 0.5 * lam * va * va / (D * S)
    if isinstance(p0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        pf = float(p0)
        qf = float(q0)
        return c_p * _dS_u0_1(float(pm2), float(pm1), pf, float(pp1), float(pp2)) + c_f * qf * abs(qf) / (pf * pf)
    n = len(p0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if (isinstance(c_p, (np.int32, np.int64, np.float64, np.float32, int, float))
            and isinstance(c_f, (np.int32, np.int64, np.float64, np.float32, int, float))):
        cp = float(c_p)
        cf = float(c_f)
        for i in range(n):
            pi = p0[i]
            qi = q0[i]
            out[i] = cp * _dS_u0_1(pm2[i], pm1[i], pi, pp1[i], pp2[i]) + cf * qi * abs(qi) / (pi * pi)
        return out
    return _eval_dS_u0(pm2, pm1, p0, pp1, pp2, c_p) + c_f * q0 * np.abs(q0) / (p0 * p0)


@njit(cache=True, error_model='numpy')
def dweno_odeqdpm2(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_d_um2(pm2, pm1, p0, 0.5 * S / dx)


@njit(cache=True, error_model='numpy')
def dweno_odeqdqp1(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dA_up1(qm1, q0, qp1, qp2, 0.5 * va / dx)


@njit(cache=True, error_model='numpy')
def dweno_odeqdqm1(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dA_um1(qm2, qm1, q0, qp1, 0.5 * va / dx)


@njit(cache=True, error_model='numpy')
def dweno_odeqdpp2(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_d_up2(p0, pp1, pp2, -0.5 * S / dx)


@njit(cache=True, error_model='numpy')
def dweno_odeqdq0(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    c_q = 0.5 * va / dx
    c_f = lam * va * va / (D * S)
    if isinstance(q0, (np.int32, np.int64, np.float64, np.float32, int, float)):
        qf = float(q0)
        return c_q * _dA_u0_1(float(qm2), float(qm1), qf, float(qp1), float(qp2)) - c_f * abs(qf) / float(p0)
    n = len(q0)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if (isinstance(c_q, (np.int32, np.int64, np.float64, np.float32, int, float))
            and isinstance(c_f, (np.int32, np.int64, np.float64, np.float32, int, float))):
        cq = float(c_q)
        cf = float(c_f)
        for i in range(n):
            qi = q0[i]
            out[i] = cq * _dA_u0_1(qm2[i], qm1[i], qi, qp1[i], qp2[i]) - cf * abs(qi) / p0[i]
        return out
    return _eval_dA_u0(qm2, qm1, q0, qp1, qp2, c_q) - c_f * np.abs(q0) / p0


@njit(cache=True, error_model='numpy')
def dweno_odeqdpm1(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dS_um1(pm2, pm1, p0, pp1, 0.5 * S / dx)


@njit(cache=True, error_model='numpy')
def dweno_odeqdqm2(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_d_um2(qm2, qm1, q0, 0.5 * va / dx)


@njit(cache=True, error_model='numpy')
def dweno_odeqdpp1(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dS_up1(pm1, p0, pp1, pp2, 0.5 * S / dx)


@njit(cache=True, error_model='numpy')
def dweno_odepdqp2(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_d_up2(q0, qp1, qp2, -0.5 * va * va / (S * dx))


@njit(cache=True, error_model='numpy')
def dweno_odepdp0(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dA_u0(pm2, pm1, p0, pp1, pp2, 0.5 * va / dx)


@njit(cache=True, error_model='numpy')
def dweno_odepdpm2(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_d_um2(pm2, pm1, p0, 0.5 * va / dx)


@njit(cache=True, error_model='numpy')
def dweno_odepdqm1(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dS_um1(qm2, qm1, q0, qp1, 0.5 * va * va / (S * dx))


@njit(cache=True, error_model='numpy')
def dweno_odepdpp2(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_d_up2(p0, pp1, pp2, 0.5 * va / dx)


@njit(cache=True, error_model='numpy')
def dweno_odepdq0(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dS_u0(qm2, qm1, q0, qp1, qp2, 0.5 * va * va / (S * dx))


@njit(cache=True, error_model='numpy')
def dweno_odepdqp1(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dS_up1(qm1, q0, qp1, qp2, 0.5 * va * va / (S * dx))


@njit(cache=True, error_model='numpy')
def dweno_odepdpm1(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dA_um1(pm2, pm1, p0, pp1, 0.5 * va / dx)


@njit(cache=True, error_model='numpy')
def dweno_odepdqm2(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_d_um2(qm2, qm1, q0, 0.5 * va * va / (S * dx))


@njit(cache=True, error_model='numpy')
def dweno_odepdpp1(pm2, pm1, p0, pp1, pp2, qm2, qm1, q0, qp1, qp2, S, va, lam, D, dx):
    return _eval_dA_up1(pm1, p0, pp1, pp2, 0.5 * va / dx)
