import numpy as np, hashlib


def normal(v):
    if isinstance(v, np.ndarray):
        return dict(
            dtype=str(v.dtype), shape=list(v.shape), sha256=hashlib.sha256(v.tobytes()).hexdigest()
        )
    if isinstance(v, np.generic):
        return normal(v.item())
    if isinstance(v, dict):
        return {str(k): normal(v[k]) for k in sorted(v, key=str)}
    if isinstance(v, (list, tuple)):
        return [normal(x) for x in v]
    if isinstance(v, set):
        return sorted(str(x) for x in v)
    if v is None or isinstance(v, (bool, str, int, float)):
        return v
    return str(v)


def inventory(g):
    return dict(
        name=g.name,
        inputs=list(g.inputs),
        outputs=list(g.outputs),
        ops=[
            dict(
                name=x.name,
                type=x.type,
                inputs=dict(x.inputs_spec),
                outputs=dict(x.outputs_spec),
                attrs=normal(x.attrs),
                show=x.show,
            )
            for x in g.ops
        ],
        tensors={
            n: dict(
                name=t.name,
                dtype=str(t.dtype),
                shape=list(t.shape),
                offset=t.offset,
                bit_strides=list(t.bit_strides),
                memory_type=str(t.memory_type),
            )
            for n, t in sorted(g.tensors.items())
        },
        constants=normal(g.constants),
        ddr_tensor=sorted(g.ddr_tensor),
        rtv_tensor=sorted(g.rtv_tensor),
    )
