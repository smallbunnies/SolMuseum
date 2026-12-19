import numpy as np
from numba import njit

__all__ = ["minmod", "minmod_flag", "switch_minmod"]


@njit(inline='always')
def _minmod_scalar(a, b, c):
    af = float(a)
    bf = float(b)
    cf = float(c)
    if af > 0.0 and bf > 0.0 and cf > 0.0:
        m = af if af < bf else bf
        return m if m < cf else cf
    if af < 0.0 and bf < 0.0 and cf < 0.0:
        m = af if af > bf else bf
        return m if m > cf else cf
    if af != af or bf != bf or cf != cf:
        return np.nan
    return 0.0


@njit(inline='always')
def _minmod_flag_scalar(a, b, c):
    af = float(a)
    bf = float(b)
    cf = float(c)
    if af > 0.0 and bf > 0.0 and cf > 0.0:
        if af <= bf and af <= cf:
            return np.int32(1)
        return np.int32(2) if bf <= cf else np.int32(3)
    if af < 0.0 and bf < 0.0 and cf < 0.0:
        if af >= bf and af >= cf:
            return np.int32(1)
        return np.int32(2) if bf >= cf else np.int32(3)
    return np.int32(0)


@njit(inline='always')
def _arr_len(x):
    if isinstance(x, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return 1
    return len(x)


@njit(inline='always')
def _get_val(x, i):
    if isinstance(x, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return float(x)
    return float(x[i])


@njit(cache=True)
def minmod(a, b, c):
    if isinstance(a, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return _minmod_scalar(a, b, c)

    n = len(a)
    if not (n == _arr_len(b) == _arr_len(c)):
        raise ValueError("Input length must be the same!")

    res = np.empty(n, dtype=np.float64)
    for i in range(n):
        af = float(a[i])
        bf = _get_val(b, i)
        cf = _get_val(c, i)
        pos = (af > 0.0) & (bf > 0.0) & (cf > 0.0)
        neg = (af < 0.0) & (bf < 0.0) & (cf < 0.0)
        mpos = af if af < bf else bf
        mpos = mpos if mpos < cf else cf
        mneg = af if af > bf else bf
        mneg = mneg if mneg > cf else cf
        has_nan = (af != af) | (bf != bf) | (cf != cf)
        res[i] = mpos if pos else (mneg if neg else (np.nan if has_nan else 0.0))
    return res


@njit(cache=True)
def minmod_flag(a, b, c):
    if isinstance(a, (np.int32, np.int64, np.float64, np.float32, int, float)):
        return _minmod_flag_scalar(a, b, c)

    n = len(a)
    if not (n == _arr_len(b) == _arr_len(c)):
        raise ValueError("Input length must be the same!")

    res = np.empty(n, dtype=np.int32)
    for i in range(n):
        af = float(a[i])
        bf = _get_val(b, i)
        cf = _get_val(c, i)
        pos = (af > 0.0) & (bf > 0.0) & (cf > 0.0)
        neg = (af < 0.0) & (bf < 0.0) & (cf < 0.0)
        fp = np.int32(1) if ((af <= bf) & (af <= cf)) else (np.int32(2) if bf <= cf else np.int32(3))
        fn = np.int32(1) if ((af >= bf) & (af >= cf)) else (np.int32(2) if bf >= cf else np.int32(3))
        res[i] = fp if pos else (fn if neg else np.int32(0))
    return res


@njit(cache=True)
def switch_minmod(a, b, c, flag):
    if isinstance(flag, (np.int32, np.int64, np.float64, np.float32, int, float)):
        if flag == 1:
            return float(a)
        elif flag == 2:
            return float(b)
        elif flag == 3:
            return float(c)
        return 0.0

    n = len(flag)

    if (isinstance(a, (np.int32, np.int64, np.float64, np.float32, int, float))
            and isinstance(b, (np.int32, np.int64, np.float64, np.float32, int, float))
            and isinstance(c, (np.int32, np.int64, np.float64, np.float32, int, float))):
        res = np.empty(n, dtype=np.float64)
        as_ = float(a)
        bs_ = float(b)
        cs_ = float(c)
        for i in range(n):
            fi = flag[i]
            res[i] = as_ if fi == 1 else (bs_ if fi == 2 else (cs_ if fi == 3 else 0.0))
        return res

    if (not isinstance(a, (np.int32, np.int64, np.float64, np.float32, int, float))
            and not isinstance(b, (np.int32, np.int64, np.float64, np.float32, int, float))
            and not isinstance(c, (np.int32, np.int64, np.float64, np.float32, int, float))
            and len(a) > 1 and len(b) > 1 and len(c) > 1):
        res = np.zeros(n, dtype=np.float64)
        for i in range(n):
            fi = flag[i]
            if fi == 1:
                res[i] = a[i]
            elif fi == 2:
                res[i] = b[i]
            elif fi == 3:
                res[i] = c[i]
        return res

    res = np.zeros(n, dtype=np.float64)
    a_step = 0 if isinstance(a, (np.int32, np.int64, np.float64, np.float32, int, float)) else (1 if len(a) > 1 else 0)
    b_step = 0 if isinstance(b, (np.int32, np.int64, np.float64, np.float32, int, float)) else (1 if len(b) > 1 else 0)
    c_step = 0 if isinstance(c, (np.int32, np.int64, np.float64, np.float32, int, float)) else (1 if len(c) > 1 else 0)
    for i in range(n):
        fi = flag[i]
        if fi == 1:
            res[i] = float(a) if isinstance(a, (np.int32, np.int64, np.float64, np.float32, int, float)) else float(a[i * a_step])
        elif fi == 2:
            res[i] = float(b) if isinstance(b, (np.int32, np.int64, np.float64, np.float32, int, float)) else float(b[i * b_step])
        elif fi == 3:
            res[i] = float(c) if isinstance(c, (np.int32, np.int64, np.float64, np.float32, int, float)) else float(c[i * c_step])
    return res
