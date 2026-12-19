"""Solarz Layer-2 C99 op-lowering plugin for SolMuseum PDE operators (EHN-004).

Exposes strict IEEE-754, zero-VLA, NaN-propagating C99 ``COpSpec`` lowering
specifications for all SolMuseum symbolic PDE operators:

- Minmod limiter: ``minmod``, ``minmod_flag``, ``switch_minmod``
- Heat pipe KT1: ``kt1_ode``, ``dkt1_odedTm1``, ``dkt1_odedT0``
- Heat pipe KT2: ``kt2_ode``, ``dkt2_odedTm2``, ``dkt2_odedTm1``,
  ``dkt2_odedT0``, ``dkt2_odedTp1``
- Gas pipe KT1: ``kt1_ode0``, ``dkt1_ode0d{pm1,p0,pp1,qm1,q0,qp1}``
- Gas pipe WENO3 (CSE-factored): ``weno_odep``, ``weno_odeq``, and all 20
  ``dweno_odep*`` / ``dweno_odeq*`` Jacobian kernels.

Registered via ``[project.entry-points."Solarz.op_lowering"]`` so neither
``Solverz`` nor ``Solarz`` depends on ``SolMuseum``, and ``SolMuseum`` stays
standalone when ``Solarz`` is not installed. All existing ``@njit`` Numba
implementations under :mod:`SolMuseum.num_api` remain intact and unchanged.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from Solarz.ir.opspec import OpRegistry
    from Solarz.ir.schema import COpSpec

_MINMOD_C_SNIPPET = """
#ifndef SOLMUSEUM_MINMOD_C_DEFINED
#define SOLMUSEUM_MINMOD_C_DEFINED

/* Strict IEEE-754 NaN-propagating minmod limiter (zero VLAs, explicit comparisons). */
static inline double solmuseum_minmod(double a, double b, double c) {
    if (isnan(a) || isnan(b) || isnan(c)) {
        return solarz_nan();
    }
    if (a > 0.0 && b > 0.0 && c > 0.0) {
        double m = (a < b) ? a : b;
        return (m < c) ? m : c;
    }
    if (a < 0.0 && b < 0.0 && c < 0.0) {
        double m = (a > b) ? a : b;
        return (m > c) ? m : c;
    }
    return 0.0;
}

static inline double solmuseum_minmod_flag(double a, double b, double c) {
    if (isnan(a) || isnan(b) || isnan(c)) {
        return solarz_nan();
    }
    if (a > 0.0 && b > 0.0 && c > 0.0) {
        if (a <= b && a <= c) {
            return 1.0;
        }
        return (b <= c) ? 2.0 : 3.0;
    }
    if (a < 0.0 && b < 0.0 && c < 0.0) {
        if (a >= b && a >= c) {
            return 1.0;
        }
        return (b >= c) ? 2.0 : 3.0;
    }
    return 0.0;
}

static inline double solmuseum_switch_minmod(double a, double b, double c, double flag) {
    if (isnan(flag)) {
        return solarz_nan();
    }
    if (flag == 1.0) {
        return a;
    }
    if (flag == 2.0) {
        return b;
    }
    if (flag == 3.0) {
        return c;
    }
    return 0.0;
}

#endif /* SOLMUSEUM_MINMOD_C_DEFINED */
""".strip()

_KT1_HEAT_C_SNIPPET = """
#ifndef SOLMUSEUM_KT1_HEAT_C_DEFINED
#define SOLMUSEUM_KT1_HEAT_C_DEFINED

static inline double solmuseum_kt1_ode(
    double Tm1, double T0, double m, double lam, double rho,
    double Cp, double S, double Tamb, double dx
) {
    return m * (-T0 + Tm1) / (S * dx * rho) - lam * (-Tamb + T0) / (Cp * S * rho);
}

static inline double solmuseum_dkt1_odedT0(
    double Tm1, double T0, double m, double lam, double rho,
    double Cp, double S, double Tamb, double dx
) {
    (void)Tm1;
    (void)T0;
    (void)Tamb;
    return -m / (S * dx * rho) - lam / (Cp * S * rho);
}

static inline double solmuseum_dkt1_odedTm1(
    double Tm1, double T0, double m, double lam, double rho,
    double Cp, double S, double Tamb, double dx
) {
    (void)Tm1;
    (void)T0;
    (void)lam;
    (void)Cp;
    (void)Tamb;
    return m / (S * dx * rho);
}

#endif /* SOLMUSEUM_KT1_HEAT_C_DEFINED */
""".strip()

_KT2_HEAT_C_SNIPPET = (
    _MINMOD_C_SNIPPET
    + "\n\n"
    + """
#ifndef SOLMUSEUM_KT2_HEAT_C_DEFINED
#define SOLMUSEUM_KT2_HEAT_C_DEFINED

static inline double solmuseum_kt2_ode(
    double Tm2, double Tm1, double T0, double Tp1,
    double m, double lam, double rho, double Cp,
    double S, double Tamb, double theta, double dx
) {
    double m_r = solmuseum_minmod(
        theta * (T0 - Tm1) / dx,
        0.5 * (-Tm1 + Tp1) / dx,
        theta * (-T0 + Tp1) / dx
    );
    double m_l = solmuseum_minmod(
        theta * (Tm1 - Tm2) / dx,
        0.5 * (T0 - Tm2) / dx,
        theta * (T0 - Tm1) / dx
    );
    return m * (-0.5 * dx * m_r + 0.5 * dx * m_l - T0 + Tm1) / (S * dx * rho)
        - lam * (-Tamb + T0) / (Cp * S * rho);
}

static inline double solmuseum_dkt2_odedT0(
    double Tm2, double Tm1, double T0, double Tp1,
    double m, double lam, double rho, double Cp,
    double S, double Tamb, double theta, double dx
) {
    (void)Tamb;
    double fl = solmuseum_minmod_flag(
        theta * (Tm1 - Tm2) / dx,
        0.5 * (T0 - Tm2) / dx,
        theta * (T0 - Tm1) / dx
    );
    double fr = solmuseum_minmod_flag(
        theta * (T0 - Tm1) / dx,
        0.5 * (-Tm1 + Tp1) / dx,
        theta * (-T0 + Tp1) / dx
    );
    double sl = solmuseum_switch_minmod(0.0, 0.5 / dx, theta / dx, fl);
    double sr = solmuseum_switch_minmod(theta / dx, 0.0, -theta / dx, fr);
    return m * (0.5 * dx * sl - 0.5 * dx * sr - 1.0) / (S * dx * rho)
        - lam / (Cp * S * rho);
}

static inline double solmuseum_dkt2_odedTm1(
    double Tm2, double Tm1, double T0, double Tp1,
    double m, double lam, double rho, double Cp,
    double S, double Tamb, double theta, double dx
) {
    (void)lam;
    (void)Cp;
    (void)Tamb;
    double fr = solmuseum_minmod_flag(
        theta * (T0 - Tm1) / dx,
        0.5 * (-Tm1 + Tp1) / dx,
        theta * (-T0 + Tp1) / dx
    );
    double fl = solmuseum_minmod_flag(
        theta * (Tm1 - Tm2) / dx,
        0.5 * (T0 - Tm2) / dx,
        theta * (T0 - Tm1) / dx
    );
    double sr = solmuseum_switch_minmod(-theta / dx, -0.5 / dx, 0.0, fr);
    double sl = solmuseum_switch_minmod(theta / dx, 0.0, -theta / dx, fl);
    return m * (-0.5 * dx * sr + 0.5 * dx * sl + 1.0) / (S * dx * rho);
}

static inline double solmuseum_dkt2_odedTp1(
    double Tm2, double Tm1, double T0, double Tp1,
    double m, double lam, double rho, double Cp,
    double S, double Tamb, double theta, double dx
) {
    (void)Tm2;
    (void)lam;
    (void)Cp;
    (void)Tamb;
    double fr = solmuseum_minmod_flag(
        theta * (T0 - Tm1) / dx,
        0.5 * (-Tm1 + Tp1) / dx,
        theta * (-T0 + Tp1) / dx
    );
    return -0.5 * m * solmuseum_switch_minmod(0.0, 0.5 / dx, theta / dx, fr) / (S * rho);
}

static inline double solmuseum_dkt2_odedTm2(
    double Tm2, double Tm1, double T0, double Tp1,
    double m, double lam, double rho, double Cp,
    double S, double Tamb, double theta, double dx
) {
    (void)Tp1;
    (void)lam;
    (void)Cp;
    (void)Tamb;
    double fl = solmuseum_minmod_flag(
        theta * (Tm1 - Tm2) / dx,
        0.5 * (T0 - Tm2) / dx,
        theta * (T0 - Tm1) / dx
    );
    return 0.5 * m * solmuseum_switch_minmod(-theta / dx, -0.5 / dx, 0.0, fl) / (S * rho);
}

#endif /* SOLMUSEUM_KT2_HEAT_C_DEFINED */
""".strip()
)

_KT1_GAS_C_SNIPPET = """
#ifndef SOLMUSEUM_KT1_GAS_C_DEFINED
#define SOLMUSEUM_KT1_GAS_C_DEFINED

static inline double solmuseum_kt1_ode0(
    double pm1, double p0, double pp1,
    double qm1, double q0, double qp1,
    double S, double va, double lam, double D, double dx
) {
    double va2 = va * va;
    return -0.5 * S * (-pm1 + pp1) / dx
        + 0.5 * va * (-2.0 * q0 + qm1 + qp1) / dx
        - 0.5 * lam * va2 * q0 * fabs(q0) / (D * S * p0);
}

static inline double solmuseum_dkt1_ode0dq0(
    double pm1, double p0, double pp1,
    double qm1, double q0, double qp1,
    double S, double va, double lam, double D, double dx
) {
    double va2 = va * va;
    (void)pm1;
    (void)pp1;
    (void)qm1;
    (void)qp1;
    return -va / dx
        - 0.5 * lam * va2 * q0 * solarz_sign(q0) / (D * S * p0)
        - 0.5 * lam * va2 * fabs(q0) / (D * S * p0);
}

static inline double solmuseum_dkt1_ode0dqp1(
    double pm1, double p0, double pp1,
    double qm1, double q0, double qp1,
    double S, double va, double lam, double D, double dx
) {
    (void)pm1;
    (void)p0;
    (void)pp1;
    (void)qm1;
    (void)q0;
    (void)qp1;
    (void)S;
    (void)lam;
    (void)D;
    return 0.5 * va / dx;
}

static inline double solmuseum_dkt1_ode0dpp1(
    double pm1, double p0, double pp1,
    double qm1, double q0, double qp1,
    double S, double va, double lam, double D, double dx
) {
    (void)pm1;
    (void)p0;
    (void)pp1;
    (void)qm1;
    (void)q0;
    (void)qp1;
    (void)va;
    (void)lam;
    (void)D;
    return -0.5 * S / dx;
}

static inline double solmuseum_dkt1_ode0dqm1(
    double pm1, double p0, double pp1,
    double qm1, double q0, double qp1,
    double S, double va, double lam, double D, double dx
) {
    (void)pm1;
    (void)p0;
    (void)pp1;
    (void)qm1;
    (void)q0;
    (void)qp1;
    (void)S;
    (void)lam;
    (void)D;
    return 0.5 * va / dx;
}

static inline double solmuseum_dkt1_ode0dpm1(
    double pm1, double p0, double pp1,
    double qm1, double q0, double qp1,
    double S, double va, double lam, double D, double dx
) {
    (void)pm1;
    (void)p0;
    (void)pp1;
    (void)qm1;
    (void)q0;
    (void)qp1;
    (void)va;
    (void)lam;
    (void)D;
    return 0.5 * S / dx;
}

static inline double solmuseum_dkt1_ode0dp0(
    double pm1, double p0, double pp1,
    double qm1, double q0, double qp1,
    double S, double va, double lam, double D, double dx
) {
    double va2 = va * va;
    (void)pm1;
    (void)pp1;
    (void)qm1;
    (void)qp1;
    (void)dx;
    return 0.5 * lam * va2 * q0 * fabs(q0) / (D * S * (p0 * p0));
}

#endif /* SOLMUSEUM_KT1_GAS_C_DEFINED */
""".strip()

_WENO3_C_SNIPPET = """
#ifndef SOLMUSEUM_WENO3_C_DEFINED
#define SOLMUSEUM_WENO3_C_DEFINED

/* CSE-factored 1-D WENO3 stencil helpers matching SolMuseum.num_api.pde.gas.num_api_weno3. */
static inline double _sm_weno_flux_sum(
    double um2, double um1, double u0, double up1, double up2
) {
    const double eps = 1.0e-6;
    double d0 = um1 - um2;
    double d1 = u0 - um1;
    double d2 = up1 - u0;
    double d3 = up2 - up1;
    double b0 = d0 * d0 + eps;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double b3 = d3 * d3 + eps;
    double q0 = b0 * b0;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double q3 = b3 * b3;
    double c_Lp_m_Rm = (q1 / (2.0 * q2 + q1) - q2 / (2.0 * q1 + q2)) * (0.5 * (d1 - d2));
    double c_Lm = (q1 / (2.0 * q0 + q1)) * (0.5 * (d0 - d1));
    double c_Rp = (q2 / (2.0 * q3 + q2)) * (0.5 * (d2 - d3));
    return -(d1 + d2) + c_Lp_m_Rm + c_Lm - c_Rp;
}

static inline double _sm_weno_flux_asym(
    double um2, double um1, double u0, double up1, double up2
) {
    const double eps = 1.0e-6;
    double d0 = um1 - um2;
    double d1 = u0 - um1;
    double d2 = up1 - u0;
    double d3 = up2 - up1;
    double b0 = d0 * d0 + eps;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double b3 = d3 * d3 + eps;
    double q0 = b0 * b0;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double q3 = b3 * b3;
    double c_Lp_p_Rm = (q1 / (2.0 * q2 + q1) + q2 / (2.0 * q1 + q2)) * (0.5 * (d1 - d2));
    double c_Lm = (q1 / (2.0 * q0 + q1)) * (0.5 * (d0 - d1));
    double c_Rp = (q2 / (2.0 * q3 + q2)) * (0.5 * (d2 - d3));
    return c_Lm + c_Rp - c_Lp_p_Rm;
}

static inline double _sm_weno_d_um2(double um2, double um1, double u0) {
    const double eps = 1.0e-6;
    double d1 = um1 - u0;
    double d2 = um2 - um1;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double inv_D = 1.0 / (2.0 * q2 + q1);
    return -q1 * (0.5 + 4.0 * b2 * d2 * (d1 - d2) * inv_D) * inv_D;
}

static inline double _sm_weno_d_up2(double u0, double up1, double up2) {
    const double eps = 1.0e-6;
    double d1 = up1 - u0;
    double d2 = up2 - up1;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double inv_D = 1.0 / (2.0 * q2 + q1);
    return -q1 * (0.5 + 4.0 * b2 * d2 * (d1 - d2) * inv_D) * inv_D;
}

static inline double _sm_weno_dS_um1(double um2, double um1, double u0, double up1) {
    const double eps = 1.0e-6;
    double d0 = um1 - um2;
    double d1 = u0 - um1;
    double d2 = up1 - u0;
    double b0 = d0 * d0 + eps;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double q0 = b0 * b0;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double inv_Lp = 1.0 / (2.0 * q2 + q1);
    double inv_Lm = 1.0 / (2.0 * q0 + q1);
    double inv_Rm = 1.0 / (2.0 * q1 + q2);
    double t_b1 = 4.0 * b1 * d1 * (d1 - d2);
    double t_Lp = q2 * (1.0 - t_b1 * inv_Lp) * inv_Lp;
    double t_Lm = 0.5 + (q1 - 4.0 * (b1 * q0 * d1 + b0 * q1 * d0) * (d0 - d1) * inv_Lm) * inv_Lm;
    double t_Rm = -q2 * (0.5 - t_b1 * inv_Rm) * inv_Rm;
    return t_Lp + t_Lm - t_Rm;
}

static inline double _sm_weno_dA_um1(double um2, double um1, double u0, double up1) {
    const double eps = 1.0e-6;
    double d0 = um1 - um2;
    double d1 = u0 - um1;
    double d2 = up1 - u0;
    double b0 = d0 * d0 + eps;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double q0 = b0 * b0;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double inv_Lp = 1.0 / (2.0 * q2 + q1);
    double inv_Lm = 1.0 / (2.0 * q0 + q1);
    double inv_Rm = 1.0 / (2.0 * q1 + q2);
    double t_b1 = 4.0 * b1 * d1 * (d1 - d2);
    double t_Lp = q2 * (1.0 - t_b1 * inv_Lp) * inv_Lp;
    double t_Lm = 0.5 + (q1 - 4.0 * (b1 * q0 * d1 + b0 * q1 * d0) * (d0 - d1) * inv_Lm) * inv_Lm;
    double t_Rm = -q2 * (0.5 - t_b1 * inv_Rm) * inv_Rm;
    return -t_Lp + t_Lm - t_Rm;
}

static inline double _sm_weno_dS_up1(double um1, double u0, double up1, double up2) {
    const double eps = 1.0e-6;
    double d1 = u0 - um1;
    double d2 = up1 - u0;
    double d3 = up2 - up1;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double b3 = d3 * d3 + eps;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double q3 = b3 * b3;
    double inv_Lp = 1.0 / (2.0 * q2 + q1);
    double inv_Rm = 1.0 / (2.0 * q1 + q2);
    double inv_Rp = 1.0 / (2.0 * q3 + q2);
    double t_b2 = 4.0 * b2 * d2 * (d1 - d2);
    double t_Lp = -q1 * (0.5 + t_b2 * inv_Lp) * inv_Lp;
    double t_Rm = q1 * (1.0 + t_b2 * inv_Rm) * inv_Rm;
    double t_Rp = 0.5 + (q2 + 4.0 * (b2 * q3 * d2 + b3 * q2 * d3) * (d2 - d3) * inv_Rp) * inv_Rp;
    return t_Lp - t_Rm - t_Rp;
}

static inline double _sm_weno_dA_up1(double um1, double u0, double up1, double up2) {
    const double eps = 1.0e-6;
    double d1 = u0 - um1;
    double d2 = up1 - u0;
    double d3 = up2 - up1;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double b3 = d3 * d3 + eps;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double q3 = b3 * b3;
    double inv_Lp = 1.0 / (2.0 * q2 + q1);
    double inv_Rm = 1.0 / (2.0 * q1 + q2);
    double inv_Rp = 1.0 / (2.0 * q3 + q2);
    double t_b2 = 4.0 * b2 * d2 * (d1 - d2);
    double t_Lp = -q1 * (0.5 + t_b2 * inv_Lp) * inv_Lp;
    double t_Rm = q1 * (1.0 + t_b2 * inv_Rm) * inv_Rm;
    double t_Rp = 0.5 + (q2 + 4.0 * (b2 * q3 * d2 + b3 * q2 * d3) * (d2 - d3) * inv_Rp) * inv_Rp;
    return -t_Lp - t_Rm + t_Rp;
}

static inline double _sm_weno_dS_u0(
    double um2, double um1, double u0, double up1, double up2
) {
    const double eps = 1.0e-6;
    double d0 = um1 - um2;
    double d1 = u0 - um1;
    double d2 = up1 - u0;
    double d3 = up2 - up1;
    double b0 = d0 * d0 + eps;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double b3 = d3 * d3 + eps;
    double q0 = b0 * b0;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double q3 = b3 * b3;
    double inv_Lp = 1.0 / (2.0 * q2 + q1);
    double inv_Lm = 1.0 / (2.0 * q0 + q1);
    double inv_Rm = 1.0 / (2.0 * q1 + q2);
    double inv_Rp = 1.0 / (2.0 * q3 + q2);
    double t_sh = 4.0 * (b1 * q2 * d1 + b2 * q1 * d2) * (d1 - d2);
    double dLp_m_dRm = (q1 + t_sh * inv_Lp) * inv_Lp - (q2 - t_sh * inv_Rm) * inv_Rm;
    double dLm = q0 * (1.0 + 4.0 * b1 * d1 * (d0 - d1) * inv_Lm) * inv_Lm;
    double dRp = q3 * (1.0 - 4.0 * b2 * d2 * (d2 - d3) * inv_Rp) * inv_Rp;
    return dLp_m_dRm + (dLm - dRp);
}

static inline double _sm_weno_dA_u0(
    double um2, double um1, double u0, double up1, double up2
) {
    const double eps = 1.0e-6;
    double d0 = um1 - um2;
    double d1 = u0 - um1;
    double d2 = up1 - u0;
    double d3 = up2 - up1;
    double b0 = d0 * d0 + eps;
    double b1 = d1 * d1 + eps;
    double b2 = d2 * d2 + eps;
    double b3 = d3 * d3 + eps;
    double q0 = b0 * b0;
    double q1 = b1 * b1;
    double q2 = b2 * b2;
    double q3 = b3 * b3;
    double inv_Lp = 1.0 / (2.0 * q2 + q1);
    double inv_Lm = 1.0 / (2.0 * q0 + q1);
    double inv_Rm = 1.0 / (2.0 * q1 + q2);
    double inv_Rp = 1.0 / (2.0 * q3 + q2);
    double t_sh = 4.0 * (b1 * q2 * d1 + b2 * q1 * d2) * (d1 - d2);
    double dLp_p_dRm = 1.0 + (q1 + t_sh * inv_Lp) * inv_Lp + (q2 - t_sh * inv_Rm) * inv_Rm;
    double dLm = q0 * (1.0 + 4.0 * b1 * d1 * (d0 - d1) * inv_Lm) * inv_Lm;
    double dRp = q3 * (1.0 - 4.0 * b2 * d2 * (d2 - d3) * inv_Rp) * inv_Rp;
    return (dLm + dRp) - dLp_p_dRm;
}

static inline double solmuseum_weno_odeq(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    double c_p = 0.5 * S / dx;
    double c_q = 0.5 * va / dx;
    double c_f = 0.5 * lam * va * va / (D * S);
    return c_p * _sm_weno_flux_sum(pm2, pm1, p0, pp1, pp2)
        + c_q * _sm_weno_flux_asym(qm2, qm1, q0, qp1, qp2)
        - c_f * q0 * fabs(q0) / p0;
}

static inline double solmuseum_weno_odep(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    double c_p = 0.5 * va / dx;
    double c_q = 0.5 * va * va / (S * dx);
    (void)lam;
    (void)D;
    return c_p * _sm_weno_flux_asym(pm2, pm1, p0, pp1, pp2)
        + c_q * _sm_weno_flux_sum(qm2, qm1, q0, qp1, qp2);
}

static inline double solmuseum_dweno_odeqdqp2(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)p0; (void)pp1; (void)pp2;
    (void)qm2; (void)qm1; (void)S; (void)lam; (void)D;
    return (0.5 * va / dx) * _sm_weno_d_up2(q0, qp1, qp2);
}

static inline double solmuseum_dweno_odeqdp0(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    double c_p = 0.5 * S / dx;
    double c_f = 0.5 * lam * va * va / (D * S);
    (void)qm2; (void)qm1; (void)qp1; (void)qp2;
    return c_p * _sm_weno_dS_u0(pm2, pm1, p0, pp1, pp2)
        + c_f * q0 * fabs(q0) / (p0 * p0);
}

static inline double solmuseum_dweno_odeqdpm2(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pp1; (void)pp2; (void)qm2; (void)qm1; (void)q0; (void)qp1; (void)qp2;
    (void)va; (void)lam; (void)D;
    return (0.5 * S / dx) * _sm_weno_d_um2(pm2, pm1, p0);
}

static inline double solmuseum_dweno_odeqdqp1(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)p0; (void)pp1; (void)pp2;
    (void)qm2; (void)S; (void)lam; (void)D;
    return (0.5 * va / dx) * _sm_weno_dA_up1(qm1, q0, qp1, qp2);
}

static inline double solmuseum_dweno_odeqdqm1(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)p0; (void)pp1; (void)pp2;
    (void)qp2; (void)S; (void)lam; (void)D;
    return (0.5 * va / dx) * _sm_weno_dA_um1(qm2, qm1, q0, qp1);
}

static inline double solmuseum_dweno_odeqdpp2(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)qm2; (void)qm1; (void)q0; (void)qp1; (void)qp2;
    (void)va; (void)lam; (void)D;
    return (-0.5 * S / dx) * _sm_weno_d_up2(p0, pp1, pp2);
}

static inline double solmuseum_dweno_odeqdq0(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    double c_q = 0.5 * va / dx;
    double c_f = lam * va * va / (D * S);
    (void)pm2; (void)pm1; (void)pp1; (void)pp2;
    return c_q * _sm_weno_dA_u0(qm2, qm1, q0, qp1, qp2) - c_f * fabs(q0) / p0;
}

static inline double solmuseum_dweno_odeqdpm1(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pp2; (void)qm2; (void)qm1; (void)q0; (void)qp1; (void)qp2;
    (void)va; (void)lam; (void)D;
    return (0.5 * S / dx) * _sm_weno_dS_um1(pm2, pm1, p0, pp1);
}

static inline double solmuseum_dweno_odeqdqm2(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)p0; (void)pp1; (void)pp2;
    (void)qp1; (void)qp2; (void)S; (void)lam; (void)D;
    return (0.5 * va / dx) * _sm_weno_d_um2(qm2, qm1, q0);
}

static inline double solmuseum_dweno_odeqdpp1(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)qm2; (void)qm1; (void)q0; (void)qp1; (void)qp2;
    (void)va; (void)lam; (void)D;
    return (0.5 * S / dx) * _sm_weno_dS_up1(pm1, p0, pp1, pp2);
}

static inline double solmuseum_dweno_odepdqp2(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)p0; (void)pp1; (void)pp2;
    (void)qm2; (void)qm1; (void)lam; (void)D;
    return (-0.5 * va * va / (S * dx)) * _sm_weno_d_up2(q0, qp1, qp2);
}

static inline double solmuseum_dweno_odepdp0(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)qm2; (void)qm1; (void)q0; (void)qp1; (void)qp2;
    (void)S; (void)lam; (void)D;
    return (0.5 * va / dx) * _sm_weno_dA_u0(pm2, pm1, p0, pp1, pp2);
}

static inline double solmuseum_dweno_odepdpm2(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pp1; (void)pp2; (void)qm2; (void)qm1; (void)q0; (void)qp1; (void)qp2;
    (void)S; (void)lam; (void)D;
    return (0.5 * va / dx) * _sm_weno_d_um2(pm2, pm1, p0);
}

static inline double solmuseum_dweno_odepdqm1(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)p0; (void)pp1; (void)pp2;
    (void)qp2; (void)lam; (void)D;
    return (0.5 * va * va / (S * dx)) * _sm_weno_dS_um1(qm2, qm1, q0, qp1);
}

static inline double solmuseum_dweno_odepdpp2(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)qm2; (void)qm1; (void)q0; (void)qp1; (void)qp2;
    (void)S; (void)lam; (void)D;
    return (0.5 * va / dx) * _sm_weno_d_up2(p0, pp1, pp2);
}

static inline double solmuseum_dweno_odepdq0(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)p0; (void)pp1; (void)pp2;
    (void)lam; (void)D;
    return (0.5 * va * va / (S * dx)) * _sm_weno_dS_u0(qm2, qm1, q0, qp1, qp2);
}

static inline double solmuseum_dweno_odepdqp1(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)p0; (void)pp1; (void)pp2;
    (void)qm2; (void)lam; (void)D;
    return (0.5 * va * va / (S * dx)) * _sm_weno_dS_up1(qm1, q0, qp1, qp2);
}

static inline double solmuseum_dweno_odepdpm1(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pp2; (void)qm2; (void)qm1; (void)q0; (void)qp1; (void)qp2;
    (void)S; (void)lam; (void)D;
    return (0.5 * va / dx) * _sm_weno_dA_um1(pm2, pm1, p0, pp1);
}

static inline double solmuseum_dweno_odepdqm2(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)pm1; (void)p0; (void)pp1; (void)pp2;
    (void)qp1; (void)qp2; (void)lam; (void)D;
    return (0.5 * va * va / (S * dx)) * _sm_weno_d_um2(qm2, qm1, q0);
}

static inline double solmuseum_dweno_odepdpp1(
    double pm2, double pm1, double p0, double pp1, double pp2,
    double qm2, double qm1, double q0, double qp1, double qp2,
    double S, double va, double lam, double D, double dx
) {
    (void)pm2; (void)qm2; (void)qm1; (void)q0; (void)qp1; (void)qp2;
    (void)S; (void)lam; (void)D;
    return (0.5 * va / dx) * _sm_weno_dA_up1(pm1, p0, pp1, pp2);
}

#endif /* SOLMUSEUM_WENO3_C_DEFINED */
""".strip()

_OP_TABLE: tuple[tuple[str, int, str, str], ...] = (
    # Minmod limiter
    ("minmod", 3, "solmuseum_minmod", _MINMOD_C_SNIPPET),
    ("minmod_flag", 3, "solmuseum_minmod_flag", _MINMOD_C_SNIPPET),
    ("switch_minmod", 4, "solmuseum_switch_minmod", _MINMOD_C_SNIPPET),
    # Heat KT1
    ("kt1_ode", 9, "solmuseum_kt1_ode", _KT1_HEAT_C_SNIPPET),
    ("dkt1_odedTm1", 9, "solmuseum_dkt1_odedTm1", _KT1_HEAT_C_SNIPPET),
    ("dkt1_odedT0", 9, "solmuseum_dkt1_odedT0", _KT1_HEAT_C_SNIPPET),
    # Heat KT2
    ("kt2_ode", 12, "solmuseum_kt2_ode", _KT2_HEAT_C_SNIPPET),
    ("dkt2_odedTm2", 12, "solmuseum_dkt2_odedTm2", _KT2_HEAT_C_SNIPPET),
    ("dkt2_odedTm1", 12, "solmuseum_dkt2_odedTm1", _KT2_HEAT_C_SNIPPET),
    ("dkt2_odedT0", 12, "solmuseum_dkt2_odedT0", _KT2_HEAT_C_SNIPPET),
    ("dkt2_odedTp1", 12, "solmuseum_dkt2_odedTp1", _KT2_HEAT_C_SNIPPET),
    # Gas KT1
    ("kt1_ode0", 11, "solmuseum_kt1_ode0", _KT1_GAS_C_SNIPPET),
    ("dkt1_ode0dpm1", 11, "solmuseum_dkt1_ode0dpm1", _KT1_GAS_C_SNIPPET),
    ("dkt1_ode0dp0", 11, "solmuseum_dkt1_ode0dp0", _KT1_GAS_C_SNIPPET),
    ("dkt1_ode0dpp1", 11, "solmuseum_dkt1_ode0dpp1", _KT1_GAS_C_SNIPPET),
    ("dkt1_ode0dqm1", 11, "solmuseum_dkt1_ode0dqm1", _KT1_GAS_C_SNIPPET),
    ("dkt1_ode0dq0", 11, "solmuseum_dkt1_ode0dq0", _KT1_GAS_C_SNIPPET),
    ("dkt1_ode0dqp1", 11, "solmuseum_dkt1_ode0dqp1", _KT1_GAS_C_SNIPPET),
    # Gas WENO3 (22 kernels)
    ("weno_odeq", 15, "solmuseum_weno_odeq", _WENO3_C_SNIPPET),
    ("weno_odep", 15, "solmuseum_weno_odep", _WENO3_C_SNIPPET),
    ("dweno_odeqdqp2", 15, "solmuseum_dweno_odeqdqp2", _WENO3_C_SNIPPET),
    ("dweno_odeqdp0", 15, "solmuseum_dweno_odeqdp0", _WENO3_C_SNIPPET),
    ("dweno_odeqdpm2", 15, "solmuseum_dweno_odeqdpm2", _WENO3_C_SNIPPET),
    ("dweno_odeqdqp1", 15, "solmuseum_dweno_odeqdqp1", _WENO3_C_SNIPPET),
    ("dweno_odeqdqm1", 15, "solmuseum_dweno_odeqdqm1", _WENO3_C_SNIPPET),
    ("dweno_odeqdpp2", 15, "solmuseum_dweno_odeqdpp2", _WENO3_C_SNIPPET),
    ("dweno_odeqdq0", 15, "solmuseum_dweno_odeqdq0", _WENO3_C_SNIPPET),
    ("dweno_odeqdpm1", 15, "solmuseum_dweno_odeqdpm1", _WENO3_C_SNIPPET),
    ("dweno_odeqdqm2", 15, "solmuseum_dweno_odeqdqm2", _WENO3_C_SNIPPET),
    ("dweno_odeqdpp1", 15, "solmuseum_dweno_odeqdpp1", _WENO3_C_SNIPPET),
    ("dweno_odepdqp2", 15, "solmuseum_dweno_odepdqp2", _WENO3_C_SNIPPET),
    ("dweno_odepdp0", 15, "solmuseum_dweno_odepdp0", _WENO3_C_SNIPPET),
    ("dweno_odepdpm2", 15, "solmuseum_dweno_odepdpm2", _WENO3_C_SNIPPET),
    ("dweno_odepdqm1", 15, "solmuseum_dweno_odepdqm1", _WENO3_C_SNIPPET),
    ("dweno_odepdpp2", 15, "solmuseum_dweno_odepdpp2", _WENO3_C_SNIPPET),
    ("dweno_odepdq0", 15, "solmuseum_dweno_odepdq0", _WENO3_C_SNIPPET),
    ("dweno_odepdqp1", 15, "solmuseum_dweno_odepdqp1", _WENO3_C_SNIPPET),
    ("dweno_odepdpm1", 15, "solmuseum_dweno_odepdpm1", _WENO3_C_SNIPPET),
    ("dweno_odepdqm2", 15, "solmuseum_dweno_odepdqm2", _WENO3_C_SNIPPET),
    ("dweno_odepdpp1", 15, "solmuseum_dweno_odepdpp1", _WENO3_C_SNIPPET),
)


def get_solarz_ops() -> dict[str, "COpSpec"]:
    """Return ``{op_name: COpSpec}`` for ``Solarz.op_lowering`` entry point."""
    from Solarz.ir.opspec import with_computed_digest
    from Solarz.ir.schema import COpSpec

    specs: dict[str, COpSpec] = {}
    for name, arity, c_func_name, c_snippet in _OP_TABLE:
        spec = COpSpec(
            name=name,
            arity=arity,
            is_pure=True,
            c_func_name=c_func_name,
            c_snippet=c_snippet,
        )
        specs[name] = with_computed_digest(spec)  # type: ignore[assignment]
    return specs


def register_solarz_ops(registry: "OpRegistry | None" = None, *, overwrite: bool = True) -> list["COpSpec"]:
    """Imperatively register all SolMuseum ``COpSpec``s into ``registry``."""
    from Solarz.ir.opspec import get_op_registry

    reg = registry if registry is not None else get_op_registry(discover_plugins=False)
    return [reg.register(spec, overwrite=overwrite) for spec in get_solarz_ops().values()]  # type: ignore[misc]


__all__ = ["get_solarz_ops", "register_solarz_ops"]
