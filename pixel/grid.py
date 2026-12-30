import math, onnx, sys
from pathlib import Path
from onnx import helper as H


def attrs(n):
    return {a.name: H.get_attribute_value(a) for a in n.attribute}


def set_attr(n, key, value):
    for a in list(n.attribute):
        if a.name == key:
            n.attribute.remove(a)
    n.attribute.append(H.make_attribute(key, value))


def main():
    q = Path(sys.argv[1])
    m = onnx.load(q / "quant_axmodel.onnx", load_external_data=False)
    ns = {n.name: n for n in m.graph.node}
    name = "/mask_predictor/kernel/kernel.2/Gemm_output_0_QuantizeLinear"
    node = ns[name]
    a = attrs(node)
    oldscale = a["output_scales"][0]
    oldzero = a["output_zeropoints"][0]
    oldbound = max(oldzero * oldscale, (65535 - oldzero) * oldscale)
    bound = 2 ** math.ceil(math.log2(2 * oldbound))
    scale = bound / 32767
    zero = 32768
    # factor two plus power-of-two rounding is fixed from the original eight-sample range.
    # The held-out image is never read by this range selection code.
    set_attr(node, "output_scales", [scale])
    set_attr(node, "output_zeropoints", [zero])
    seen = set()
    todo = list(node.output)
    patches = [dict(op_name=name, attrs=dict(output_scales=[scale], output_zeropoints=[zero]))]
    views = {
        "AxSlice",
        "AxGather",
        "AxReshape",
        "AxTranspose",
        "AxIdentity",
        "AxSqueeze",
        "AxUnsqueeze",
    }
    while todo:
        var = todo.pop()
        if var in seen:
            continue
        seen.add(var)
        for n in m.graph.node:
            for i, v in enumerate(n.input):
                if v != var:
                    continue
                if n.op_type in views:
                    todo.extend(n.output)
                    continue
                a = attrs(n)
                assert n.op_type in ["AxQuantizedMul", "AxQuantizedAdd"], (n.name, n.op_type)
                ss = list(a["input_scales"])
                zz = list(a["input_zeropoints"])
                assert abs(ss[i] - oldscale) < 1e-12 and zz[i] == oldzero, (n.name, a)
                ss[i] = scale
                zz[i] = zero
                set_attr(n, "input_scales", ss)
                set_attr(n, "input_zeropoints", zz)
                patches.append(
                    dict(op_name=n.name, attrs=dict(input_scales=ss, input_zeropoints=zz))
                )
    assert len(patches) == 3, patches
    onnx.save(m, q / "quant_axmodel.onnx")


if __name__ == "__main__":
    main()
