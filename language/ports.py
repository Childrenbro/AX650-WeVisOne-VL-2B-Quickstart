def rename(g, mapping):
    def n(x):
        return mapping.get(x, x)

    for op in g.ops:
        op.inputs_spec = {k: n(v) for k, v in op.inputs_spec.items()}
        op.outputs_spec = {k: n(v) for k, v in op.outputs_spec.items()}
    tensors = {}
    for key, t in g.tensors.items():
        t.name = n(key)
        tensors[n(key)] = t
    g.tensors = tensors
    g.constants = {n(k): v for k, v in g.constants.items()}
    g.inputs = [n(x) for x in g.inputs]
    g.outputs = [n(x) for x in g.outputs]
    g.ddr_tensor = {n(x) for x in g.ddr_tensor}
    g.rtv_tensor = {n(x) for x in g.rtv_tensor}
    g.build_inout_degrees()
    return g
