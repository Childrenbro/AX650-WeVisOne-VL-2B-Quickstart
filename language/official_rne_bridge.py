def append_bridge(g, source, feature, output, tag, implementation="fast"):
    shape = tuple(g.tensors[source].shape)
    assert implementation == "fast"
    from official_rne_fast_bridge import make_bridge as builder

    ops, tensors, constants = builder(g, shape)
    mapping = {n: tag + n for n in tensors}
    mapping.update({"input": source, "feature": feature, "output": output})
    for name, t in tensors.items():
        if name == "input":
            continue
        t.name = mapping[name]
        g.tensors[t.name] = t
    for o in ops:
        o.name = tag + o.name
        o.inputs_spec = {k: mapping[v] for k, v in o.inputs_spec.items()}
        o.outputs_spec = {k: mapping[v] for k, v in o.outputs_spec.items()}
    g.ops.extend(ops)
    g.constants.update({mapping[k]: v for k, v in constants.items()})
    g.inputs.append(feature)
    g.ddr_tensor.update(mapping.values())
    return output
