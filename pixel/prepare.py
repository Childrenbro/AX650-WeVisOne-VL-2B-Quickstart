from pathlib import Path
import math, tarfile, io
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as H, numpy_helper as NH, TensorProto as T
from onnx.utils import Extractor

ROOT = Path("work/pixel")
ROOT.mkdir(exist_ok=True, parents=True)
calib = Path("pixel/calib/decoder_0")


def session(p):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])


def sample(i):
    with tarfile.open((ROOT if i == 7 else calib) / f"input_{i:02d}.tar") as t:
        member = next(m for m in t if m.name.endswith(".npy"))
        return np.load(io.BytesIO(t.extractfile(member).read()))


def box():
    original = Path("pixel/source/decoder_0.onnx")
    m = onnx.shape_inference.infer_shapes(onnx.load(original))
    cut = "/transformer/Concat_output_0"
    host = Extractor(m).extract_model(["boxes01"], [cut])
    onnx.save(host, ROOT / "host_box_reference.onnx")
    host_session = session(ROOT / "host_box_reference.onnx")
    for n in m.graph.node:
        for i, value in enumerate(n.input):
            if value == cut:
                n.input[i] = "box_cxcywh"
            elif value == "/query_builder/box_position/Concat_output_0":
                n.input[i] = "box_fourier"
    for v in list(m.graph.input) + list(m.graph.value_info):
        if v.name == "/query_builder/box_position/Concat_output_0":
            v.name = "box_fourier"
    m.graph.input.append(H.make_tensor_value_info("box_cxcywh", T.FLOAT, [1, 4]))
    # All exported public shapes are fixed. Fold shape-only box dependencies, not box values.
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.input}
    for i, node in enumerate(list(m.graph.node)):
        if node.op_type == "Shape" and node.input[0] in shapes and all(shapes[node.input[0]]):
            m.graph.node[i].CopyFrom(
                H.make_node(
                    "Constant",
                    [],
                    list(node.output),
                    name=node.name,
                    value=H.make_tensor(
                        node.name + "_static",
                        T.INT64,
                        [len(shapes[node.input[0]])],
                        shapes[node.input[0]],
                    ),
                )
            )
    names = [
        "image",
        "visual_5",
        "visual_11",
        "visual_17",
        "visual_23",
        "t_seg",
        "box_fourier",
        "box_cxcywh",
    ]
    m = Extractor(m).extract_model(names, [v.name for v in m.graph.output])
    onnx.checker.check_model(m)
    path = ROOT / "decoder_0.onnx"
    onnx.save(m, path)

    with tarfile.open(calib / "boxes.tar") as tin, tarfile.open(ROOT / "input_07.tar", "w") as tout:
        for item in tin:
            if not item.name.endswith(".npy"):
                continue
            boxes = np.load(io.BytesIO(tin.extractfile(item).read()))
            value = host_session.run(None, {"boxes01": boxes})[0]
            b = io.BytesIO()
            np.save(b, value, allow_pickle=False)
            member = tarfile.TarInfo(item.name)
            member.size = b.tell()
            b.seek(0)
            tout.addfile(member, b)


def norm():
    original = ROOT / "decoder_0.onnx"
    m = onnx.shape_inference.infer_shapes(onnx.load(original))
    before = {t.name: NH.to_array(t).copy() for t in m.graph.initializer}
    nodes = list(m.graph.node)
    vi = {v.name: v for v in list(m.graph.value_info) + list(m.graph.input)}
    constants = {t.name: NH.to_array(t) for t in m.graph.initializer}
    for n in nodes:
        if n.op_type == "Constant":
            constants[n.output[0]] = NH.to_array(
                next(a.t for a in n.attribute if a.name == "value")
            )
    # Exported Resize/shape expressions leave spatial dimensions symbolic even for this
    # fixed 1024/40x40 ABI. Observe shape-only outputs once; no activation is altered.
    probe = onnx.load(original)
    probe_nodes = []
    probe_outputs = []
    gn_shapes = {}
    for i, node in enumerate(n for n in nodes if n.op_type == "InstanceNormalization"):
        scope = node.name.rsplit("/", 1)[0] + "/"
        first = next(n for n in nodes if n.name == scope + "Reshape")
        name = "gn_shape_probe_" + str(i)
        probe_nodes.append(H.make_node("Shape", [first.input[0]], [name], name=name))
        probe_outputs.append(H.make_tensor_value_info(name, T.INT64, [4]))
        gn_shapes[scope] = name
    probe.graph.node.extend(probe_nodes)
    del probe.graph.output[:]
    probe.graph.output.extend(probe_outputs)
    probe_path = ROOT / "gn_shape_probe.onnx"
    onnx.save(probe, probe_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    ps = ort.InferenceSession(str(probe_path), opts, providers=["CPUExecutionProvider"])
    pf = {v.name: sample(i).reshape(v.shape) for i, v in enumerate(ps.get_inputs())}
    observed = dict(zip([v.name for v in ps.get_outputs()], ps.run(None, pf)))
    del ps, pf, probe
    gn = []
    replacement = {}
    for node in nodes:
        if node.op_type != "InstanceNormalization":
            continue
        scope = node.name.rsplit("/", 1)[0] + "/"
        first = next(n for n in nodes if n.name == scope + "Reshape")
        end = next(n for n in nodes if n.name == scope + "Add")
        shape = [int(v) for v in observed[gn_shapes[scope]]]
        assert all(shape), shape
        groups = constants[node.input[1]].size
        assert np.all(constants[node.input[1]] == 1) and np.all(constants[node.input[2]] == 0)
        length = math.prod(shape[1:]) // groups
        block = 1
        while block * 2 <= 1024 and length % (block * 2) == 0:
            block *= 2
        blocked = [shape[0], groups, length // block, block]
        attrs = {a.name: H.get_attribute_value(a) for a in node.attribute}
        eps = float(attrs.get("epsilon", 1e-5))
        prefix = scope + "Stat"
        new = []
        block_shape = prefix + "Shape"
        eps_name = prefix + "Epsilon"
        m.graph.initializer.extend(
            [
                NH.from_array(np.array(blocked, dtype="int64"), block_shape),
                NH.from_array(np.array(eps, dtype="float32"), eps_name),
            ]
        )

        def op(kind, inputs, out, **kw):
            name = prefix + out
            new.append(H.make_node(kind, inputs, [name + "_out"], name=name, **kw))
            return name + "_out"

        x = node.input[0]
        xb = op("Reshape", [x, block_shape], "Reshape")
        mu0 = op("ReduceMean", [xb], "Mean0", axes=[-1], keepdims=0)
        mu = op("ReduceMean", [mu0], "Mean1", axes=[-1], keepdims=1)
        delta = op("Sub", [x, mu], "Sub")
        sq = op("Mul", [delta, delta], "Square")
        sb = op("Reshape", [sq, block_shape], "VarReshape")
        v0 = op("ReduceMean", [sb], "Var0", axes=[-1], keepdims=0)
        variance = op("ReduceMean", [v0], "Var1", axes=[-1], keepdims=1)
        ve = op("Add", [variance, eps_name], "EpsilonAdd")
        sd = op("Sqrt", [ve], "Sqrt")
        new.append(H.make_node("Div", [delta, sd], list(node.output), name=prefix + "Div"))
        replacement[node.name] = new
        producer = next(n for n in nodes if first.input[0] in n.output)
        assert producer.op_type == "Conv", (scope, producer.op_type)
        gn.append(
            dict(
                scope=scope,
                start=first.input[0],
                end=end.output[0],
                conv=producer.name,
                groups=int(groups),
                epsilon=eps,
                blocked_shape=blocked,
            )
        )
    del m.graph.node[:]
    for n in nodes:
        m.graph.node.extend(replacement.get(n.name, [n]))
    for name, value in before.items():
        assert np.array_equal(
            NH.to_array(next(t for t in m.graph.initializer if t.name == name)), value
        )
    path = ROOT / "decoder_0_gn_boundary.onnx"
    onnx.checker.check_model(m)
    onnx.save(m, path)
    protected = [
        n.name
        for n in m.graph.node
        if any(n.name.startswith(g["scope"]) for g in gn)
        and n.op_type in ["Add", "Sub", "Mul", "Div", "ReduceMean", "Sqrt"]
    ]
    assert len(gn) == 10 and len(protected) == 110


def projection():
    src = ROOT / "decoder_0_gn_boundary.onnx"
    m = onnx.load(src)
    nodes = list(m.graph.node)
    mm = next(n for n in nodes if n.name == "ax650_mask_matmul_multiply")
    assert mm.op_type == "MatMul"
    post = next(n for n in nodes if n.op_type == "Reshape" and n.input[0] == mm.output[0])
    shape = "mask_projection_kernel_shape"
    axes = "mask_projection_reduce_axes"
    m.graph.initializer.extend(
        [
            NH.from_array(np.array([1, 64, 1, 1], dtype="int64"), shape),
            NH.from_array(np.array([1], dtype="int64"), axes),
        ]
    )
    new = [
        H.make_node(
            "Reshape",
            [mm.input[0], shape],
            ["mask_projection_kernel_4d"],
            name="mask_projection_kernel_view",
        ),
        H.make_node(
            "Mul",
            ["mask_projection_kernel_4d", "/pixel_fusion/Add_output_0"],
            ["mask_projection_products"],
            name="mask_projection_product",
        ),
        H.make_node(
            "ReduceSum",
            ["mask_projection_products", axes],
            list(post.output),
            name="mask_projection_sum",
            keepdims=0,
        ),
    ]
    del m.graph.node[:]
    for node in nodes:
        if node.name == mm.name:
            m.graph.node.extend(new)
        elif node.name != post.name:
            m.graph.node.append(node)
    before = onnx.load(src)
    active_float = {
        t.name: NH.to_array(t)
        for t in before.graph.initializer
        if t.data_type == T.FLOAT and any(t.name in n.input for n in before.graph.node)
    }
    m = Extractor(m).extract_model(
        [v.name for v in m.graph.input], [v.name for v in m.graph.output]
    )
    after = {t.name: NH.to_array(t) for t in m.graph.initializer}
    assert all(n in after and np.array_equal(v, after[n]) for n, v in active_float.items())
    onnx.checker.check_model(m)
    target = ROOT / "decoder_0_integer_projection.onnx"
    onnx.save(m, target)


def public():
    source = Path("pixel/source/decoder_1.onnx")
    m = onnx.load(str(source))
    aliases = {"/pixel_fusion/Add_output_0": "pixel_feature", "/Squeeze_output_0": "query_vector"}
    for n in m.graph.node:
        for items in [n.input, n.output]:
            for i, name in enumerate(items):
                items[i] = aliases.get(name, name)
    for items in [m.graph.input, m.graph.output, m.graph.value_info]:
        for v in items:
            v.name = aliases.get(v.name, v.name)
    m = onnx.shape_inference.infer_shapes(m)
    onnx.save(m, str(ROOT / "decoder_1_public.onnx"))


def coarse():
    source = ROOT / "decoder_1_public.onnx"
    m = onnx.load(source)
    before = len(m.graph.node)
    target = next(n for n in m.graph.node if n.name == "/mask_predictor/Add")
    assert list(target.output) == ["/mask_predictor/Add_output_0"]
    old = target.output[0]
    changes = []
    for n in m.graph.node:
        for i, x in enumerate(n.input):
            if x == old:
                n.input[i] = "mask_logits_coarse"
                changes.append(dict(node=n.name, port=i))
    assert changes
    required = {x.name for x in m.graph.output}
    keep = []
    for n in reversed(m.graph.node):
        if required.intersection(n.output):
            keep.append(n)
            required.update(n.input)
    m.graph.ClearField("node")
    m.graph.node.extend(reversed(keep))
    initializers = [x for x in m.graph.initializer if x.name in required]
    m.graph.ClearField("initializer")
    m.graph.initializer.extend(initializers)
    infos = [x for x in m.graph.value_info if x.name in required]
    m.graph.ClearField("value_info")
    m.graph.value_info.extend(infos)
    assert not any(n.name.startswith("/mask_predictor/") for n in m.graph.node)
    assert not any(n.op_type == "MatMul" for n in m.graph.node)
    model = ROOT / "decoder_1_inherited_coarse.onnx"
    onnx.checker.check_model(m)
    onnx.save(m, model)


if __name__ == "__main__":
    box()
    norm()
    projection()
    public()
    coarse()
