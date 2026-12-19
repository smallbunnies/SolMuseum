"""Tests for SolMuseum's ``Solarz.op_lowering`` Layer-2 C99 plugin (EHN-004)."""
from __future__ import annotations

import numpy as np
import pytest

from Solverz import Eqn, Model, Ode, Opt, Param, TimeSeriesParam, Var, made_numerical
from Solverz.integrator import Rodas4
from SolMuseum.pde import heat_pipe, ngs_pipe
from SolMuseum.pde.basic import minmod, minmod_flag, switch_minmod
from SolMuseum.solarz_ops import get_solarz_ops

Solarz = pytest.importorskip("Solarz")


EXPECTED_OPS = {
    "minmod",
    "minmod_flag",
    "switch_minmod",
    "kt1_ode",
    "dkt1_odedTm1",
    "dkt1_odedT0",
    "kt2_ode",
    "dkt2_odedTm2",
    "dkt2_odedTm1",
    "dkt2_odedT0",
    "dkt2_odedTp1",
    "kt1_ode0",
    "dkt1_ode0dpm1",
    "dkt1_ode0dp0",
    "dkt1_ode0dpp1",
    "dkt1_ode0dqm1",
    "dkt1_ode0dq0",
    "dkt1_ode0dqp1",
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
}


def test_op_lowering_plugin_discovery():
    from Solarz.ir.opspec import OpRegistry, get_op_registry
    from Solarz.ir.schema import COpSpec

    specs = get_solarz_ops()
    assert set(specs.keys()) == EXPECTED_OPS
    for name, spec in specs.items():
        assert isinstance(spec, COpSpec)
        assert spec.name == name
        assert spec.layer == 2
        assert spec.c_func_name.startswith("solmuseum_")
        assert spec.digest
        assert "fmin(" not in spec.c_snippet
        assert "fmax(" not in spec.c_snippet

    # Fresh registry discovery via Solarz.op_lowering entry point
    fresh = OpRegistry(load_builtins=True, load_plugins=True)
    assert "SolMuseum" in fresh.plugin_info()
    for name in EXPECTED_OPS:
        hit = fresh.get(name)
        assert isinstance(hit, COpSpec), f"{name} not discovered via Solarz.op_lowering"

    # Global singleton registry also exposes all SolMuseum ops
    reg = get_op_registry(discover_plugins=True)
    for name in EXPECTED_OPS:
        assert isinstance(reg.get(name), COpSpec)


def test_minmod_and_switch_minmod_solarz_parity_and_nan(tmp_path):
    from Solarz.ir.lower import lower_to_solir

    rng = np.random.default_rng(202612)
    n = 24
    x0 = rng.uniform(-3.0, 3.0, size=n)
    x0[:6] = np.array([1.0, 2.0, -1.0, -2.0, 0.0, 1.5])
    b0 = rng.uniform(-3.0, 3.0, size=n)
    b0[:6] = np.array([2.0, 2.0, -3.0, -2.0, 1.0, -0.5])
    c0 = rng.uniform(-3.0, 3.0, size=n)
    c0[:6] = np.array([3.0, 1.0, -2.0, -1.0, 2.0, 1.5])

    m = Model()
    m.x = Var("x", x0)
    m.b = Var("b", b0)
    m.c = Var("c", c0)
    m.eq1 = Eqn("eq1", minmod(m.x, m.b, m.c) - m.x)
    m.eq2 = Eqn("eq2", switch_minmod(m.x, 2.0 * m.b, -m.c, minmod_flag(m.x, m.b, m.c)) - m.b)
    m.eq3 = Eqn("eq3", m.c - m.x)

    ae, y0 = m.create_instance()
    ir = lower_to_solir(ae, y0, sparse=True)
    assert len(ir.py_callbacks) == 0
    assert {op.name for op in ir.c_ops} >= {"minmod", "minmod_flag", "switch_minmod"}

    num_nb = made_numerical(ae, y0, sparse=True, backend="module")
    num_sz = made_numerical(ae, y0, sparse=True, backend="Solarz", directory=str(tmp_path / "sz_cache"))

    y_arr = y0.array.copy()
    F_nb = num_nb.F(y_arr, num_nb.p)
    F_sz = num_sz.F(y_arr, num_sz.p)
    np.testing.assert_allclose(F_sz, F_nb, rtol=1e-15, atol=1e-15)

    J_nb = num_nb.J(y_arr, num_nb.p).tocsc()
    J_sz = num_sz.J(y_arr, num_sz.p).tocsc()
    np.testing.assert_allclose(J_sz.toarray(), J_nb.toarray(), rtol=1e-15, atol=1e-15)

    # Strict IEEE-754 NaN propagation on minmod, minmod_flag, and switch_minmod
    for pos in (0, 2, 4):
        y_nan = y_arr.copy()
        y_nan[pos] = np.nan
        F_nan = num_sz.F(y_nan, num_sz.p)
        J_nan = num_sz.J(y_nan, num_sz.p).toarray()
        assert np.isnan(F_nan[pos]), f"minmod swallowed NaN at index {pos}"
        assert np.isnan(F_nan[n + pos]), f"switch_minmod/minmod_flag swallowed NaN at index {pos}"
        assert np.isnan(J_nan[pos, pos]), f"d(minmod)/dx swallowed NaN at index {pos}"
        assert np.isnan(J_nan[n + pos, pos]), f"d(switch_minmod)/dx swallowed NaN at index {pos}"

    # Direct NaN on the 2nd/3rd argument (even when 1st arg is 0.0)
    y_nan_b = y_arr.copy()
    y_nan_b[n + 4] = np.nan
    F_nan_b = num_sz.F(y_nan_b, num_sz.p)
    assert np.isnan(F_nan_b[4])
    assert np.isnan(F_nan_b[n + 4])


def test_heat_pipe_kt1_kt2_solarz_parity_and_nan(tmp_path):
    from Solarz.ir.lower import lower_to_solir

    M = 12
    dx = 250.0
    lam = 1.0 / 0.35
    Cp = 4182.0
    D = 1.4
    S = np.pi * (D / 2.0) ** 2
    rho = 960.0
    Tamb = -10.0

    # Non-uniform temperature profile so minmod selects non-trivial branches
    x = np.linspace(0.0, 1.0, M + 1)
    T0 = 85.0 - 15.0 * x + 4.0 * np.sin(3.0 * np.pi * x)

    m = Model()
    m.T = Var("T", T0)
    m.m = Param("m", 2400.0 * rho / 1000.0)
    m.lam = Param("lam", lam)
    m.rho = Param("rho", rho)
    m.S = Param("S", S)
    m.Tamb = Param("Tamb", Tamb)
    m.Cp = Param("Cp", Cp)
    m.dt = Param("dt", 60.0)
    m.__dict__.update(
        heat_pipe(m.T, m.m, m.lam, m.rho, m.Cp, m.S, m.Tamb, dx, m.dt, M, "1", method="kt2")
    )
    m.Tsrc = TimeSeriesParam("Tsrc", [T0[0], T0[0] + 5.0], [0.0, 600.0])
    m.Bd = Eqn("Bd", m.Tsrc - m.T[0])

    dae, y0 = m.create_instance()
    ir = lower_to_solir(dae, y0, sparse=True)
    assert len(ir.py_callbacks) == 0
    assert {"kt1_ode", "kt2_ode"} <= {op.name for op in ir.c_ops}

    num_nb = made_numerical(dae, y0, sparse=True, backend="module")
    num_sz = made_numerical(
        dae, y0, sparse=True, backend="Solarz", directory=str(tmp_path / "sz_heat_kt2")
    )

    y_arr = y0.array.copy()
    F_nb = num_nb.F(120.0, y_arr, num_nb.p)
    F_sz = num_sz.F(120.0, y_arr, num_sz.p)
    np.testing.assert_allclose(F_sz, F_nb, rtol=1e-15, atol=1e-15)

    J_nb = num_nb.J(120.0, y_arr, num_nb.p).tocsc()
    J_sz = num_sz.J(120.0, y_arr, num_sz.p).tocsc()
    np.testing.assert_allclose(J_sz.toarray(), J_nb.toarray(), rtol=1e-15, atol=1e-15)

    # NaN propagation through kt2_ode & dkt2_oded*
    y_nan = y_arr.copy()
    y_nan[M // 2] = np.nan
    F_nan = num_sz.F(120.0, y_nan, num_sz.p)
    J_nan = num_sz.J(120.0, y_nan, num_sz.p).toarray()
    assert np.any(np.isnan(F_nan))
    assert np.any(np.isnan(J_nan))

    # Short time-domain solve parity
    tspan = np.linspace(0.0, 300.0, 11)
    sol_nb = Rodas4()(num_nb, tspan, y0, Opt(rtol=1e-6, atol=1e-8))
    sol_sz = Rodas4()(num_sz, tspan, y0, Opt(rtol=1e-6, atol=1e-8))
    np.testing.assert_allclose(sol_sz.Y["T"], sol_nb.Y["T"], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("method", ["kt1", "kt2", "weno3"])
def test_gas_pipe_pde_solarz_parity_and_nan(tmp_path, method):
    from Solarz.ir.lower import lower_to_solir

    M = 14
    dx = 500.0
    dt = 60.0
    va = 340.0
    D = 0.5901
    S = np.pi * (D / 2.0) ** 2
    lam = 0.03

    # Smooth + perturbed pressure/flow profiles to excite all WENO3/KT2 branches
    s = np.linspace(0.0, 1.0, M + 1)
    p_init = 6.6e6 - 3.5e5 * s + 2.0e4 * np.sin(4.0 * np.pi * s)
    q_init = 14.0 + 1.5 * np.cos(3.0 * np.pi * s)

    m = Model()
    m.p = Var("p", p_init)
    m.q = Var("q", q_init)
    m.lam = Param("lam", lam)
    m.va = Param("va", va)
    m.D = Param("D", D)
    m.S = Param("S", S)
    m.__dict__.update(ngs_pipe(m.p, m.q, m.lam, m.va, m.D, m.S, dx, dt, M, "1", method=method))
    m.pb = TimeSeriesParam("pb", [p_init[0], p_init[0] - 5.0e5], [0.0, 600.0])
    m.qb = Param("qb", float(q_init[-1]))
    m.bd1 = Eqn("bd1", m.p[0] - m.pb)
    m.bd2 = Eqn("bd2", m.q[M] - m.qb)

    dae, y0 = m.create_instance()
    ir = lower_to_solir(dae, y0, sparse=True)
    assert len(ir.py_callbacks) == 0
    if method == "kt2":
        assert {"minmod", "minmod_flag", "switch_minmod"} <= {op.name for op in ir.c_ops}
    elif method == "weno3":
        assert {"weno_odep", "weno_odeq"} <= {op.name for op in ir.c_ops}

    num_nb = made_numerical(dae, y0, sparse=True, backend="module")
    num_sz = made_numerical(
        dae, y0, sparse=True, backend="Solarz", directory=str(tmp_path / f"sz_gas_{method}")
    )

    y_arr = y0.array.copy()
    F_nb = num_nb.F(60.0, y_arr, num_nb.p)
    F_sz = num_sz.F(60.0, y_arr, num_sz.p)
    # Physical gas pressure is ~6.6e6 Pa, so second-difference cancellation in
    # characteristic boundaries / KT2 limiters amplifies 1-2 ULP to ~5e-10 abs
    # (~1e-11 rel). Direct kernel <= 1e-15 parity is verified separately below.
    np.testing.assert_allclose(F_sz, F_nb, rtol=1e-11, atol=1e-9)

    J_nb = num_nb.J(60.0, y_arr, num_nb.p).tocsc()
    J_sz = num_sz.J(60.0, y_arr, num_sz.p).tocsc()
    np.testing.assert_allclose(J_sz.toarray(), J_nb.toarray(), rtol=1e-13, atol=1e-13)

    # NaN propagation check
    y_nan = y_arr.copy()
    y_nan[M // 2] = np.nan
    F_nan = num_sz.F(60.0, y_nan, num_sz.p)
    J_nan = num_sz.J(60.0, y_nan, num_sz.p).toarray()
    assert np.any(np.isnan(F_nan))
    assert np.any(np.isnan(J_nan))

    # Short time-domain solve parity
    tspan = np.linspace(0.0, 120.0, 7)
    sol_nb = Rodas4()(num_nb, tspan, y0, Opt(rtol=1e-7, atol=1e-9))
    sol_sz = Rodas4()(num_sz, tspan, y0, Opt(rtol=1e-7, atol=1e-9))
    np.testing.assert_allclose(sol_sz.Y["p"], sol_nb.Y["p"], rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(sol_sz.Y["q"], sol_nb.Y["q"], rtol=1e-5, atol=1e-5)


def test_weno3_direct_kernels_solarz_parity_and_nan(tmp_path):
    """Verify weno_odep, weno_odeq, and all 20 Jacobian derivatives match Numba <= 1e-15."""
    from Solarz.ir.lower import lower_to_solir
    from SolMuseum.pde.gas.weno3.weno_pipe import weno_odep, weno_odeq

    n = 8
    s = np.linspace(0.0, 1.0, n + 4)
    p0 = 6.6e6 - 3.5e5 * s + 2.0e4 * np.sin(4.0 * np.pi * s)
    q0 = 14.0 + 1.5 * np.cos(3.0 * np.pi * s)

    m = Model()
    m.p = Var("p", p0)
    m.q = Var("q", q0)
    m.S = Param("S", np.pi * (0.5901 / 2.0) ** 2)
    m.va = Param("va", 340.0)
    m.lam = Param("lam", 0.03)
    m.D = Param("D", 0.5901)
    m.dx = Param("dx", 500.0)
    m.eq_wp = Eqn(
        "eq_wp",
        weno_odep(
            m.p[0:n], m.p[1:n + 1], m.p[2:n + 2], m.p[3:n + 3], m.p[4:n + 4],
            m.q[0:n], m.q[1:n + 1], m.q[2:n + 2], m.q[3:n + 3], m.q[4:n + 4],
            m.S, m.va, m.lam, m.D, m.dx,
        ),
    )
    m.eq_wq = Eqn(
        "eq_wq",
        weno_odeq(
            m.p[0:n], m.p[1:n + 1], m.p[2:n + 2], m.p[3:n + 3], m.p[4:n + 4],
            m.q[0:n], m.q[1:n + 1], m.q[2:n + 2], m.q[3:n + 3], m.q[4:n + 4],
            m.S, m.va, m.lam, m.D, m.dx,
        ),
    )
    m.bd_p = Eqn("bd_p", m.p[0:4] - 1.0)
    m.bd_q = Eqn("bd_q", m.q[0:4] - 1.0)

    ae, y0 = m.create_instance()
    ir = lower_to_solir(ae, y0, sparse=True)
    assert len(ir.py_callbacks) == 0
    assert {"weno_odep", "weno_odeq"} <= {op.name for op in ir.c_ops}

    num_nb = made_numerical(ae, y0, sparse=True, backend="module")
    num_sz = made_numerical(ae, y0, sparse=True, backend="Solarz", directory=str(tmp_path / "sz_weno"))

    F_nb = num_nb.F(y0.array, num_nb.p)
    F_sz = num_sz.F(y0.array, num_sz.p)
    np.testing.assert_allclose(F_sz, F_nb, rtol=1e-15, atol=1e-15)

    J_nb = num_nb.J(y0.array, num_nb.p).toarray()
    J_sz = num_sz.J(y0.array, num_sz.p).toarray()
    np.testing.assert_allclose(J_sz, J_nb, rtol=1e-15, atol=1e-15)

    y_nan = y0.array.copy()
    y_nan[4] = np.nan
    assert np.any(np.isnan(num_sz.F(y_nan, num_sz.p)))
    assert np.any(np.isnan(num_sz.J(y_nan, num_sz.p).toarray()))


def test_kt1_gas_direct_kernels_solarz_parity_and_nan(tmp_path):
    """Verify kt1_ode0 and all 6 dkt1_ode0d* C99 kernels match Numba <= 1e-15."""
    from sympy import Integer
    from SolMuseum.pde.basic import SolPde
    from Solarz.ir.lower import lower_to_solir

    varnames = ["pm1", "p0", "pp1", "qm1", "q0", "qp1"]
    derivs = [type(f"dkt1_ode0d{vn}", (SolPde,), {"arglength": 11}) for vn in varnames]

    class kt1_ode0(SolPde):
        arglength = 11

        def fdiff(self, argindex=1):
            if 1 <= argindex <= len(varnames):
                return derivs[argindex - 1](*self.args)
            return Integer(0)

    n = 6
    s = np.linspace(0.0, 1.0, n + 2)
    p0 = 6.6e6 - 3.5e5 * s + 2.0e4 * np.sin(4.0 * np.pi * s)
    q0 = 14.0 + 1.5 * np.cos(3.0 * np.pi * s)

    m = Model()
    m.p = Var("p", p0)
    m.q = Var("q", q0)
    m.S = Param("S", np.pi * (0.5901 / 2.0) ** 2)
    m.va = Param("va", 340.0)
    m.lam = Param("lam", 0.03)
    m.D = Param("D", 0.5901)
    m.dx = Param("dx", 500.0)
    m.eq_k = Eqn(
        "eq_k",
        kt1_ode0(
            m.p[0:n], m.p[1:n + 1], m.p[2:n + 2],
            m.q[0:n], m.q[1:n + 1], m.q[2:n + 2],
            m.S, m.va, m.lam, m.D, m.dx,
        ),
    )
    m.eq_p = Eqn("eq_p", m.p - 1.0)
    m.eq_q = Eqn("eq_q", m.q[0:2] - 1.0)

    ae, y0 = m.create_instance()
    ir = lower_to_solir(ae, y0, sparse=True)
    assert len(ir.py_callbacks) == 0
    assert {
        "kt1_ode0",
        "dkt1_ode0dpm1", "dkt1_ode0dp0", "dkt1_ode0dpp1",
        "dkt1_ode0dqm1", "dkt1_ode0dq0", "dkt1_ode0dqp1",
    } <= {op.name for op in ir.c_ops}

    num_nb = made_numerical(ae, y0, sparse=True, backend="module")
    num_sz = made_numerical(ae, y0, sparse=True, backend="Solarz", directory=str(tmp_path / "sz_kt1_gas"))

    F_nb = num_nb.F(y0.array, num_nb.p)
    F_sz = num_sz.F(y0.array, num_sz.p)
    np.testing.assert_allclose(F_sz, F_nb, rtol=1e-15, atol=1e-15)

    J_nb = num_nb.J(y0.array, num_nb.p).toarray()
    J_sz = num_sz.J(y0.array, num_sz.p).toarray()
    np.testing.assert_allclose(J_sz, J_nb, rtol=1e-15, atol=1e-15)

    y_nan = y0.array.copy()
    y_nan[2] = np.nan
    assert np.any(np.isnan(num_sz.F(y_nan, num_sz.p)))
    assert np.any(np.isnan(num_sz.J(y_nan, num_sz.p).toarray()))


def test_existing_numba_api_intact():
    import SolMuseum.num_api as na

    assert float(na.minmod(1.0, 2.0, 3.0)) == 1.0
    assert int(na.minmod_flag(3.0, 2.0, 1.0)) == 3
    assert float(na.switch_minmod(10.0, 20.0, 30.0, 2)) == 20.0
    assert np.isfinite(float(na.kt1_ode(80.0, 79.0, 100.0, 2.0, 960.0, 4182.0, 1.5, -10.0, 250.0)))
    assert np.isfinite(float(na.kt2_ode(81.0, 80.0, 79.0, 78.0, 100.0, 2.0, 960.0, 4182.0, 1.5, -10.0, 1.0, 250.0)))
    assert np.isfinite(float(na.kt1_ode0(6.6e6, 6.5e6, 6.4e6, 14.0, 14.1, 14.2, 0.27, 340.0, 0.03, 0.59, 500.0)))
    assert np.isfinite(
        float(
            na.weno_odep(
                6.62e6, 6.61e6, 6.60e6, 6.59e6, 6.58e6,
                14.0, 14.1, 14.2, 14.3, 14.4,
                0.27, 340.0, 0.03, 0.59, 500.0,
            )
        )
    )
    assert np.isfinite(
        float(
            na.weno_odeq(
                6.62e6, 6.61e6, 6.60e6, 6.59e6, 6.58e6,
                14.0, 14.1, 14.2, 14.3, 14.4,
                0.27, 340.0, 0.03, 0.59, 500.0,
            )
        )
    )
