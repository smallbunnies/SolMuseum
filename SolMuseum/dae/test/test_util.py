import numpy as np
import pytest
import Solverz
from Solverz import Model, Var, Param, Eqn, Ode

from SolMuseum.util import rename_mdl


def test_rename_mdl_basic():
    m = Model()
    m.x = Var('x_u1', 1.0)
    m.y = Var('y_u1', 3.0)
    m.k = Param('k_u1', 3.0)
    m.e1 = Eqn('e1_u1', m.y - m.k * m.x)
    m.o1 = Ode('o1_u1', -m.k * m.x, diff_var=m.x)

    out = rename_mdl(m, 'u1')
    assert out is m
    for attr in ('x_u1', 'y_u1', 'k_u1', 'e1_u1', 'o1_u1'):
        assert hasattr(m, attr)
    for old in ('x', 'y', 'k', 'e1', 'o1'):
        assert not hasattr(m, old)

    sdae, y0 = m.create_instance()
    assert np.isclose(y0['x_u1'][0], 1.0)
    assert np.isclose(y0['y_u1'][0], 3.0)
    assert sdae.eqn_size == 2


def test_rename_mdl_handles_intermediate():
    if not hasattr(Solverz, "Intermediate"):
        pytest.skip("requires Solverz>=0.12.0")
    from Solverz import Intermediate

    m = Model()
    m.x = Var('x_u1', 1.0)
    m.y = Var('y_u1', 3.0)
    m.k = Param('k_u1', 3.0)
    m.z = Intermediate('z_u1', m.k * m.x)
    m.e1 = Eqn('e1_u1', m.y - m.z)
    m.o1 = Ode('o1_u1', -m.z, diff_var=m.x)

    out = rename_mdl(m, 'u1')
    assert out is m
    for attr in ('x_u1', 'y_u1', 'k_u1', 'z_u1', 'e1_u1', 'o1_u1'):
        assert hasattr(m, attr)
    for old in ('x', 'y', 'k', 'z', 'e1', 'o1'):
        assert not hasattr(m, old)

    sdae, y0 = m.create_instance()
    assert 'z_u1' in m.inter_dict
    assert np.isclose(y0['x_u1'][0], 1.0)
    assert np.isclose(y0['y_u1'][0], 3.0)
    assert sdae.eqn_size == 2
