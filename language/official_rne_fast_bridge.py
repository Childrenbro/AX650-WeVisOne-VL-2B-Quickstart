"""Compact RNE adapter: derive BF16 ULP from an adjacent RTZ value.

For normal positive BF16 q, RTZ(q*129/128) is its successor.
Cap the probe at the second-largest finite BF16 to avoid FP32 overflow;
use 2**-133 for subnormals. Integer AxRound provides the nearest-even step.
Device validation is mandatory: FP32 division semantics are backend-dependent.
"""

import copy
import numpy as np


def make_bridge(g, io_shape):
    T = type(next(iter(g.tensors.values())))
    template = g.ops[0]
    tensors = {}
    constants = {}
    ops = []

    def tensor(n, d):
        tensors[n] = T(n, io_shape, dtype=d)
        return n

    def const(n, v):
        constants[n] = np.asarray([v], dtype=np.float32)
        tensors[n] = T(n, (1,), dtype="FP32")
        return n

    def op(n, k, ins, d, attrs=None):
        tensor(n, d)
        p = copy.deepcopy(template)
        p.name = n
        p.type = k
        p.inputs_spec = ins
        p.outputs_spec = {"r": n}
        p.attrs.clear()
        p.attrs.update(attrs or {})
        ops.append(p)
        return n

    def cast(n, x, d):
        return op(n, "AxCast", {"x": x}, d, {"to": d})

    def binary(n, k, x, y):
        return op(n, k, {"x": x, "y": y}, "FP32", {"output_dtype": "FP32"})

    x = tensor("input", "BF16")
    y = tensor("feature", "BF16")
    s = binary("sum", "AxAdd", cast("x32", x, "FP32"), cast("y32", y, "FP32"))
    raw = cast("raw", s, "BF16")
    q = op("absolute", "AxAbs", {"x": cast("q32", raw, "FP32")}, "FP32")
    base = binary("base", "AxMin", q, const("cap", np.ldexp(254.0, 120)))
    probe = binary("probe", "AxMul", base, const("factor", 129 / 128))
    nxt = cast("successor32", cast("successor", probe, "BF16"), "FP32")
    delta = binary("delta", "AxSub", nxt, base)
    ulp = binary("ulp", "AxMax", delta, const("min_ulp", np.ldexp(1.0, -133)))
    normalized = binary("normalized", "AxDiv", s, ulp)
    rounded = op("rounded", "AxRound", {"x": normalized}, "S32")
    value = binary("value", "AxMul", cast("rounded32", rounded, "FP32"), ulp)
    bf = cast("rounded_bf", value, "BF16")
    zero = op("is_zero", "AxEqual", {"x": s, "y": const("zero", 0)}, "U8")
    op(
        "output",
        "AxWhere",
        {"condition": zero, "x": raw, "y": bf},
        "BF16",
        {"output_dtype": "BF16"},
    )
    return ops, tensors, constants
