"""Canonical row-major matrix multiplication tensor and baseline."""

import numpy as np


def _parse_shape(shape):
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise ValueError("shape must contain m, n, p")
    if any(type(size) is not int or size < 1 for size in shape):
        raise ValueError("shape dimensions must be positive Python integers")
    return tuple(shape)


def naive_decomposition(shape, field="Z"):
    """Return the m*n*p canonical unit terms as JSON-compatible lists."""
    m, n, p = _parse_shape(shape)
    if type(field) is not str or field not in ("F2", "Z", "Q"):
        raise ValueError("field must be F2, Z, or Q")
    u, v, w = [], [], []
    for i in range(m):
        for k in range(n):
            for j in range(p):
                row_u, row_v, row_w = [0] * (m * n), [0] * (n * p), [0] * (m * p)
                row_u[i * n + k] = 1
                row_v[k * p + j] = 1
                row_w[i * p + j] = 1
                u.append(row_u)
                v.append(row_v)
                w.append(row_w)
    return {"shape": [m, n, p], "field": field, "U": u, "V": v, "W": w}


def target_tensor(shape):
    """Return T[a, b, c] for row-major A, B and C indices."""
    m, n, p = _parse_shape(shape)
    target = np.zeros((m * n, n * p, m * p), dtype=np.int8)
    for k in range(n):
        for i in range(m):
            for j in range(p):
                target[i * n + k, k * p + j, i * p + j] = 1
    return target
