from pathlib import Path
import numpy as np, onnx, gc, math
from onnx import helper, numpy_helper, shape_inference, TensorProto
from onnx.utils import Extractor
from collections import Counter

ROOT = Path("work/export")


def einsum():
    source = ROOT / "pixel_decoder_1obj_blocked.onnx"
    model = shape_inference.infer_shapes(onnx.load(str(source)))
    shapes = {
        v.name: [
            d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim
        ]
        for v in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output)
    }
    used = {n for node in model.graph.node for n in list(node.input) + list(node.output)}
    nodes = []
    changes = []
    for node in model.graph.node:
        if node.op_type != "Einsum":
            nodes.append(node)
            continue
        equation = next(
            helper.get_attribute_value(a) for a in node.attribute if a.name == "equation"
        )
        assert equation == b"qc,chw->qhw", equation
        q, c = shapes[node.input[0]]
        channels, h, w = shapes[node.input[1]]
        assert all(isinstance(x, int) and x > 0 for x in [q, c, channels]) and c == channels, (
            q,
            c,
            channels,
            h,
            w,
        )
        prefix = "ax650_mask_matmul"
        names = [
            prefix + s
            for s in [
                "_flat_shape",
                "_query_shape",
                "_spatial_indices",
                "_feature_shape",
                "_spatial_shape",
                "_out_shape",
                "_flat",
                "_product",
            ]
        ]
        assert not any(n in used for n in names)
        flat_shape, query_shape, indices, feature_shape, spatial_shape, out_shape, flat, product = (
            names
        )
        model.graph.initializer.extend(
            [
                numpy_helper.from_array(np.array([c, -1], dtype=np.int64), flat_shape),
                numpy_helper.from_array(np.array([q], dtype=np.int64), query_shape),
                numpy_helper.from_array(np.array([1, 2], dtype=np.int64), indices),
            ]
        )
        nodes.extend(
            [
                helper.make_node("Shape", [node.input[1]], [feature_shape], name=prefix + "_shape"),
                helper.make_node(
                    "Gather",
                    [feature_shape, indices],
                    [spatial_shape],
                    axis=0,
                    name=prefix + "_spatial",
                ),
                helper.make_node(
                    "Concat",
                    [query_shape, spatial_shape],
                    [out_shape],
                    axis=0,
                    name=prefix + "_output_shape",
                ),
                helper.make_node(
                    "Reshape", [node.input[1], flat_shape], [flat], name=prefix + "_reshape_in"
                ),
                helper.make_node(
                    "MatMul", [node.input[0], flat], [product], name=prefix + "_multiply"
                ),
                helper.make_node(
                    "Reshape", [product, out_shape], list(node.output), name=prefix + "_reshape_out"
                ),
            ]
        )
        changes.append(dict(equation=equation.decode(), query=[q, c], feature=[channels, h, w]))
    assert len(changes) == 1, changes
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    target = ROOT / "pixel_decoder_1obj_matmul.onnx"
    onnx.save(model, str(target))
    onnx.checker.check_model(str(target))


def common_ops():
    source = ROOT / "pixel_decoder_1obj_matmul.onnx"
    model = shape_inference.infer_shapes(onnx.load(str(source)))
    shapes = {
        v.name: [
            d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim
        ]
        for v in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output)
    }
    constants = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    constants[n.output[0]] = numpy_helper.to_array(a.t)
    used = {n for node in model.graph.node for n in list(node.input) + list(node.output)}

    def add(value, name):
        assert name not in used, name
        used.add(name)
        model.graph.initializer.append(numpy_helper.from_array(value, name))
        return name

    nodes = []
    changes = Counter()
    for i, node in enumerate(model.graph.node):
        prefix = f"ax650_common_{i}"
        if node.op_type == "Gather":
            value = constants.get(node.input[1])
            if value is not None and value.ndim == 0:
                original = node.output[0]
                axis = next(
                    (helper.get_attribute_value(a) for a in node.attribute if a.name == "axis"), 0
                )
                rank = len(shapes[node.input[0]]) if node.input[0] in shapes else None
                if axis < 0:
                    assert rank is not None, node.name
                    axis += rank
                node.input[1] = add(value.reshape(1), prefix + "_index")
                middle = prefix + "_gather"
                assert middle not in used
                used.add(middle)
                node.output[0] = middle
                axes = add(np.array([axis], dtype=np.int64), prefix + "_axes")
                nodes.extend(
                    [
                        node,
                        helper.make_node(
                            "Squeeze", [middle, axes], [original], name=prefix + "_restore_rank"
                        ),
                    ]
                )
                changes["gather_scalar_to_vector_squeeze"] += 1
                continue
            assert value is not None and value.ndim == 1, (node.name, "Unreviewed Gather index")
        if node.op_type == "Pow":
            value = constants.get(node.input[1])
            assert value is not None and value.ndim == 0 and float(value) == 2.0, node.name
            node.input[1] = add(value.reshape(()), prefix + "_exponent")
            changes["pow_scalar_initializer"] += 1
        if node.op_type == "Gemm":
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            assert attrs.get("alpha", 1.0) == 1.0 and attrs.get("beta", 1.0) == 1.0, node.name
            keep = [a for a in node.attribute if a.name not in ["alpha", "beta"]]
            del node.attribute[:]
            node.attribute.extend(keep)
            changes["gemm_remove_default_alpha_beta"] += 1
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    target = ROOT / "pixel_decoder_1obj_common_ops.onnx"
    onnx.save(model, str(target))
    onnx.checker.check_model(str(target))


def host_log():
    source = ROOT / "pixel_decoder_1obj_common_ops.onnx"
    model = onnx.load(str(source))
    expected = {
        "/query_builder/box_position/Log": "box_log_width",
        "/query_builder/box_position/Log_1": "box_log_height",
    }
    changes = []
    for node in model.graph.node:
        if node.op_type != "Log":
            continue
        assert node.name in expected, node.name
        name = expected[node.name]
        assert name not in {v.name for v in model.graph.input}
        model.graph.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]))
        old = node.name
        node.op_type = "Identity"
        node.domain = ""
        del node.input[:]
        node.input.append(name)
        del node.attribute[:]
        changes.append(dict(original=old, host_input=name))
    assert len(changes) == 2
    # Remove newly dead width/height paths without changing surviving arithmetic.
    needed = {v.name for v in model.graph.output}
    retained = []
    for node in reversed(model.graph.node):
        if any(v in needed for v in node.output):
            retained.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(retained))
    tensors = [t for t in model.graph.initializer if t.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(tensors)
    del model.graph.value_info[:]
    target = ROOT / "pixel_decoder_1obj_host_log.onnx"
    onnx.save(model, str(target))
    onnx.checker.check_model(str(target))
    assert not any(n.op_type == "Log" for n in model.graph.node)


SOURCE = ROOT / "pixel_decoder_1obj_host_log.onnx"
OUT = ROOT / "stages"
FOURIER = "/query_builder/box_position/Concat_output_0"
PIXEL = "/pixel_fusion/Add_output_0"
QUERY = "/Squeeze_output_0"
SEMANTIC = "/highres_refine/semantic/semantic.2/Mul_1_output_0"
FEATURE = "/highres_refine/blocks_s2/blocks_s2.1/Add_output_0"
CUTS = {
    FOURIER: [1, 256],
    PIXEL: [1, 64, 512, 512],
    QUERY: [1, 192],
    SEMANTIC: [1, 48, 512, 512],
    FEATURE: [1, 48, 512, 512],
    "mask_logits": [1, 1024, 1024],
    "mask_logits_aux": [1, 512, 512],
    "mask_logits_coarse": [1, 512, 512],
}
PARTS = [
    ("host_fourier", ["boxes01", "box_log_width", "box_log_height"], [FOURIER]),
    (
        "decoder_0",
        ["image", "visual_5", "visual_11", "visual_17", "visual_23", "t_seg", "boxes01", FOURIER],
        [PIXEL, QUERY, "mask_logits_coarse"],
    ),
    (
        "decoder_1",
        ["image", PIXEL, QUERY, "mask_logits_coarse"],
        [SEMANTIC, FEATURE, "mask_logits_aux"],
    ),
    ("decoder_2", ["image", SEMANTIC, FEATURE, QUERY, "mask_logits_aux"], ["mask_logits"]),
]


def split():
    model = onnx.load(str(SOURCE))
    graph_names = {o for n in model.graph.node for o in n.output}
    assert set(CUTS) <= graph_names

    def declare(name, shape):
        found = False
        for items in [model.graph.value_info, model.graph.output]:
            for item in items:
                if item.name == name:
                    item.CopyFrom(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
                    found = True
        if not found:
            model.graph.value_info.append(
                helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            )

    for name, shape in CUTS.items():
        declare(name, shape)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ins, outs in PARTS:
        graph = Extractor(model).extract_model(ins, outs)
        onnx.checker.check_model(graph)
        path = OUT / (name + ".onnx")
        onnx.save(graph, str(path))


RENAMES = {
    "/highres_refine/semantic/semantic.2/Mul_1_output_0": "semantic_s2_nhwc",
    "/highres_refine/blocks_s2/blocks_s2.1/Add_output_0": "feature_s2_nhwc",
}


def public():
    SOURCE = ROOT / "stages"
    OUT = Path("pixel/source")
    OUT.mkdir(parents=True, exist_ok=True)
    (SOURCE / "decoder_0.onnx").replace(OUT / "decoder_0.onnx")
    m1 = onnx.load(str(SOURCE / "decoder_1.onnx"))
    for old, new in RENAMES.items():
        index = next(i for i, v in enumerate(m1.graph.output) if v.name == old)
        m1.graph.node.append(
            helper.make_node("Transpose", [old], [new], perm=[0, 2, 3, 1], name="public_" + new)
        )
        m1.graph.output[index].CopyFrom(
            helper.make_tensor_value_info(new, TensorProto.FLOAT, [1, 512, 512, 48])
        )
    p1 = OUT / "decoder_1.onnx"
    onnx.save(m1, str(p1))
    onnx.checker.check_model(str(p1))
    m2 = onnx.load(str(SOURCE / "decoder_2.onnx"))
    prefix = []
    for old, new in RENAMES.items():
        index = next(i for i, v in enumerate(m2.graph.input) if v.name == old)
        m2.graph.input[index].CopyFrom(
            helper.make_tensor_value_info(new, TensorProto.FLOAT, [1, 512, 512, 48])
        )
        prefix.append(
            helper.make_node("Transpose", [new], [old], perm=[0, 3, 1, 2], name="restore_" + new)
        )
        if old not in {v.name for v in m2.graph.value_info}:
            m2.graph.value_info.append(
                helper.make_tensor_value_info(old, TensorProto.FLOAT, [1, 48, 512, 512])
            )
    nodes = prefix + list(m2.graph.node)
    del m2.graph.node[:]
    m2.graph.node.extend(nodes)

    onnx.save(m2, ROOT / "decoder_2.onnx")


CONDITION = "/highres_refine/Add_10_output_0"
BLOCK0 = "/highres_refine/blocks_s1/blocks_s1.0/Add_output_0"
PREVIOUS = "/highres_refine/Cast_23_output_0"
INTERFACES = {
    CONDITION: dict(
        name="s1_conditioned_nhwc",
        shape=[1, 48, 1024, 1024],
        public_shape=[1, 1024, 1024, 48],
        forward=[0, 2, 3, 1],
        reverse=[0, 3, 1, 2],
    ),
    BLOCK0: dict(
        name="s1_block0_nhwc",
        shape=[1, 48, 1024, 1024],
        public_shape=[1, 1024, 1024, 48],
        forward=[0, 2, 3, 1],
        reverse=[0, 3, 1, 2],
    ),
    PREVIOUS: dict(
        name="s1_base_logits_hw_t",
        shape=[1, 1024, 1024],
        public_shape=[1, 1024, 1024],
        forward=[0, 2, 1],
        reverse=[0, 2, 1],
    ),
}


def wrap(graph):
    prefix = []
    for item in graph.graph.input:
        old = item.name
        if old not in INTERFACES:
            continue
        meta = INTERFACES[old]
        item.CopyFrom(
            helper.make_tensor_value_info(meta["name"], TensorProto.FLOAT, meta["public_shape"])
        )
        prefix.append(
            helper.make_node(
                "Transpose",
                [meta["name"]],
                [old],
                perm=meta["reverse"],
                name="restore_" + meta["name"],
            )
        )
        if old not in {v.name for v in graph.graph.value_info}:
            graph.graph.value_info.append(
                helper.make_tensor_value_info(old, TensorProto.FLOAT, meta["shape"])
            )
    if prefix:
        nodes = prefix + list(graph.graph.node)
        del graph.graph.node[:]
        graph.graph.node.extend(nodes)
    for item in graph.graph.output:
        old = item.name
        if old not in INTERFACES:
            continue
        meta = INTERFACES[old]
        graph.graph.node.append(
            helper.make_node(
                "Transpose",
                [old],
                [meta["name"]],
                perm=meta["forward"],
                name="public_" + meta["name"],
            )
        )
        item.CopyFrom(
            helper.make_tensor_value_info(meta["name"], TensorProto.FLOAT, meta["public_shape"])
        )
    return graph


def refine():
    SOURCE = ROOT / "decoder_2.onnx"
    OUT = Path("pixel/source")
    model = onnx.load(str(SOURCE))
    produced = {o for n in model.graph.node for o in n.output}
    assert set(INTERFACES) <= produced
    for name, meta in INTERFACES.items():
        found = False
        for item in model.graph.value_info:
            if item.name == name:
                item.CopyFrom(helper.make_tensor_value_info(name, TensorProto.FLOAT, meta["shape"]))
                found = True
        if not found:
            model.graph.value_info.append(
                helper.make_tensor_value_info(name, TensorProto.FLOAT, meta["shape"])
            )
    original_inputs = [v.name for v in model.graph.input]
    parts = [
        ("decoder_2a", original_inputs, [CONDITION, PREVIOUS]),
        ("decoder_2b", [CONDITION], [BLOCK0]),
        ("decoder_2c", [BLOCK0, PREVIOUS], ["mask_logits"]),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, ins, outs in parts:
        graph = wrap(Extractor(model).extract_model(ins, outs))
        onnx.checker.check_model(graph)
        path = OUT / (name + ".onnx")
        onnx.save(graph, str(path))


if __name__ == "__main__":
    einsum()
    common_ops()
    host_log()
    split()
    public()
    refine()
