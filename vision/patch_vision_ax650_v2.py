"""Static ONNX rewrite only. Does not run inference or Pulsar2."""

from pathlib import Path
import json
import os
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path("vision")
SRC = ROOT / "wevisone_vision_640.onnx"
DST = ROOT / "wevisone_vision_640_ax650_v2.onnx"
REPORT = ROOT / "wevisone_vision_640_ax650_v2_changes.json"


def main():
    if DST.exists() or REPORT.exists():
        raise FileExistsError("Candidate/report already exists; no overwrite performed")
    model = onnx.load(str(SRC))
    dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    if dims != [1, 3, 1600, 512]:
        raise ValueError(f"This patch is only for fixed 640 input: {dims}")
    graph = model.graph
    init = {t.name: t for t in graph.initializer}
    producers = {out: n for n in graph.node for out in n.output}
    used = set(init) | set(producers) | {x.name for x in graph.input}

    def fresh(base):
        name = base
        i = 0
        while name in used:
            i += 1
            name = f"{base}_{i}"
        used.add(name)
        return name

    def const_array(name):
        if name in init:
            return numpy_helper.to_array(init[name])
        n = producers.get(name)
        if n is None or n.op_type != "Constant":
            raise ValueError(f"Expected constant: {name}")
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if "value" not in attrs:
            raise ValueError(f"Expected tensor Constant: {name}")
        return numpy_helper.to_array(attrs["value"])

    report = {
        "source": str(SRC),
        "candidate": str(DST),
        "pow_constants_to_initializers": 0,
        "gemm_default_attributes_removed": 0,
        "conv3d_to_conv2d": 0,
        "inference_verified": False,
        "pulsar2_compiled": False,
        "patch_reshape_shapes": [[1600, 1536, 1, 1], [1600, 1024, 1, 1, 1]],
    }
    nodes = []
    for n in graph.node:
        if n.op_type == "Pow":
            exponent = const_array(n.input[1])
            if exponent.shape != () or float(exponent) != 2.0:
                raise ValueError(f"Unexpected Pow exponent: {n.name}")
            if n.input[1] not in init:
                name = fresh("ax650_pow_exponent")
                tensor = numpy_helper.from_array(np.asarray(exponent).reshape(()), name)
                graph.initializer.append(tensor)
                init[name] = tensor
                n.input[1] = name
                report["pow_constants_to_initializers"] += 1
        if n.op_type == "Gemm":
            retained = []
            for a in n.attribute:
                if a.name in ("alpha", "beta"):
                    if float(helper.get_attribute_value(a)) != 1.0:
                        raise ValueError(f"Nondefault Gemm attribute: {n.name}")
                    report["gemm_default_attributes_removed"] += 1
                else:
                    retained.append(a)
            del n.attribute[:]
            n.attribute.extend(retained)
        if n.op_type == "Conv" and len(init[n.input[1]].dims) == 5:
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            weight = numpy_helper.to_array(init[n.input[1]])
            if list(weight.shape) != [1024, 3, 2, 16, 16]:
                raise ValueError("Unexpected Conv3D weight shape")
            if attrs.get("strides") != [2, 16, 16] or attrs.get("pads", [0] * 6) != [0] * 6:
                raise ValueError("Unexpected stride/padding")
            if attrs.get("dilations", [1] * 3) != [1] * 3 or attrs.get("group", 1) != 1:
                raise ValueError("Unexpected dilation/group")
            if attrs.get("auto_pad", b"NOTSET") != b"NOTSET":
                raise ValueError("Unexpected auto_pad")
            upstream = producers[n.input[0]]
            while upstream.op_type == "Cast":
                upstream = producers[upstream.input[0]]
            if upstream.op_type != "Reshape" or const_array(upstream.input[1]).tolist() != [
                -1,
                3,
                2,
                16,
                16,
            ]:
                raise ValueError("Conv3D input must be one 3x2x16x16 patch")
            flat_shape = fresh("ax650_patch_flat_shape")
            back_shape = fresh("ax650_patch_restore_shape")
            wname = fresh("ax650_patch_conv2d_weight")
            for name, arr in [
                (flat_shape, np.array([1600, 1536, 1, 1], dtype=np.int64)),
                (back_shape, np.array([1600, 1024, 1, 1, 1], dtype=np.int64)),
                (wname, np.ascontiguousarray(weight.reshape(1024, 1536, 1, 1))),
            ]:
                graph.initializer.append(numpy_helper.from_array(arr, name))
            flat = fresh("ax650_patch_flat")
            convout = fresh("ax650_patch_conv2d_out")
            convinputs = [flat, wname] + list(n.input[2:])
            nodes.extend(
                [
                    helper.make_node(
                        "Reshape", [n.input[0], flat_shape], [flat], name="ax650_patch_flatten"
                    ),
                    helper.make_node(
                        "Conv",
                        convinputs,
                        [convout],
                        name="ax650_patch_conv2d",
                        kernel_shape=[1, 1],
                        strides=[1, 1],
                        pads=[0, 0, 0, 0],
                        dilations=[1, 1],
                        group=1,
                    ),
                    helper.make_node(
                        "Reshape", [convout, back_shape], list(n.output), name="ax650_patch_restore"
                    ),
                ]
            )
            report["conv3d_to_conv2d"] += 1
            continue
        nodes.append(n)
    if report["conv3d_to_conv2d"] != 1:
        raise ValueError("Expected exactly one Conv3D conversion")
    del graph.node[:]
    graph.node.extend(nodes)
    # Remove only unused Constant nodes and initializers, including old Conv3D weights.
    references = {name for n in graph.node for name in n.input} | {x.name for x in graph.output}
    keepnodes = [
        n for n in graph.node if n.op_type != "Constant" or any(o in references for o in n.output)
    ]
    del graph.node[:]
    graph.node.extend(keepnodes)
    keepinit = [t for t in graph.initializer if t.name in references]
    del graph.initializer[:]
    graph.initializer.extend(keepinit)
    finalinit = {t.name: t for t in graph.initializer}
    for n in graph.node:
        if n.op_type == "Pow":
            assert n.input[1] in finalinit and list(finalinit[n.input[1]].dims) == []
        if n.op_type == "Conv":
            assert len(finalinit[n.input[1]].dims) == 4
    onnx.checker.check_model(model)
    temporary = DST.with_suffix(".onnx.partial")
    onnx.save(model, str(temporary))
    onnx.checker.check_model(str(temporary))
    os.replace(temporary, DST)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Static graph checks passed. Numerical equivalence NOT tested.")


if __name__ == "__main__":
    main()
