import Solverz
from Solverz import Model, Var, Param, Eqn, Ode

_INTERMEDIATE = getattr(Solverz, 'Intermediate', None)
_RENAME_TYPES = (Var, Param, Eqn, Ode) + (
    (_INTERMEDIATE,) if _INTERMEDIATE is not None else ()
)


def rename_mdl(m: Model, newname):
    """Suffix every Var / Param / Eqn / Ode / Intermediate attribute of ``m``
    with ``_<newname>`` to prevent namespace collisions when merging models."""
    ele_name_list = []
    new_dict = dict()
    for ele_name, value in m.__dict__.items():
        if isinstance(value, _RENAME_TYPES):
            new_dict[ele_name + '_' + newname] = value
            ele_name_list.append(ele_name)

    # dictionary keys not allowed to be changed during iteration
    for ele_name in ele_name_list:
        m.__dict__.pop(ele_name)
    m.__dict__.update(new_dict)

    return m
