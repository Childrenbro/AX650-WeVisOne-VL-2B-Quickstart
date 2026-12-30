"""Connect existing official Graph operators; never rebuild Transformer arithmetic."""

import copy
from official_graph_tools import inventory


def prefix(g, tag):
    g = copy.deepcopy(g)
    before = inventory(g)
    mapping = {
        n: (n if n in ["indices", "mask"] else tag + n) for n in set(g.tensors) | set(g.constants)
    }
    for op in g.ops:
        op.name = tag + op.name
        op.inputs_spec = {k: mapping[v] for k, v in op.inputs_spec.items()}
        op.outputs_spec = {k: mapping[v] for k, v in op.outputs_spec.items()}
    tensors = {}
    for n, t in g.tensors.items():
        t.name = mapping[n]
        tensors[mapping[n]] = t
    g.tensors = tensors
    g.constants = {mapping[n]: v for n, v in g.constants.items()}
    g.inputs = [mapping[n] for n in g.inputs]
    g.outputs = [mapping[n] for n in g.outputs]
    g.ddr_tensor = {mapping[n] for n in g.ddr_tensor}
    g.rtv_tensor = {mapping[n] for n in g.rtv_tensor}
    assert [x["attrs"] for x in before["ops"]] == [x["attrs"] for x in inventory(g)["ops"]], (
        "Operator attributes changed"
    )
    return g


def connect(layers, deepstack=False, rne_verified=False, rne_impl="fast"):
    ids = sorted(layers)
    assert ids == list(range(ids[0], ids[-1] + 1)), "Layers must be consecutive"
    if any(i in [0, 1, 2] for i in ids[:-1]):
        if not deepstack or not rne_verified:
            raise RuntimeError(
                "Crossing layers 0..2 requires explicit DeepStack injection and the device-verified exact RNE bridge"
            )
    g = prefix(layers[ids[0]], f"L{ids[0]}.")
    for previous, current in zip(ids, ids[1:]):
        h = prefix(layers[current], f"L{current}.")
        bridge = f"L{previous}.output"
        old = f"L{current}.input"
        source = bridge
        assert (
            str(g.tensors[bridge].dtype) == str(h.tensors[old].dtype) == "BF16"
            and g.tensors[bridge].shape == h.tensors[old].shape
        )
        if deepstack and previous in [0, 1, 2]:
            from official_rne_bridge import append_bridge

            source = append_bridge(
                g,
                bridge,
                f"deepstack_{previous}",
                f"DS{previous}.output",
                f"DS{previous}.",
                implementation=rne_impl,
            )
        for op in h.ops:
            op.inputs_spec = {k: (source if v == old else v) for k, v in op.inputs_spec.items()}
        del h.tensors[old]
        h.inputs.remove(old)
        h.ddr_tensor.discard(old)
        h.rtv_tensor.discard(old)
        for n, t in h.tensors.items():
            if n in g.tensors:
                assert n in ["indices", "mask"] and str(t) == str(g.tensors[n])
            else:
                g.tensors[n] = t
        g.ops += h.ops
        g.constants.update(h.constants)
        g.inputs += [n for n in h.inputs if n not in g.inputs]
        g.outputs.remove(bridge)
        g.outputs += h.outputs
        g.ddr_tensor |= h.ddr_tensor
        g.rtv_tensor |= h.rtv_tensor
    g.name = "official_merged_" + str(ids[0]) + "_" + str(ids[-1])
    g.build_inout_degrees()
    return g
