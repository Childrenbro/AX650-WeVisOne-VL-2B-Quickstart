"""Split fixed-640 vision ONNX into four stages. No inference or compilation."""

from pathlib import Path
import gc
import json
import re
import onnx
from onnx import helper, TensorProto
from onnx.utils import Extractor

ROOT = Path("vision")
SOURCE = ROOT / "wevisone_vision_640_ax650_v2.onnx"
OUTPUT = ROOT / "split4"
CUTS = [f"/blocks.{i}/Add_1_output_0" for i in [5, 11, 17, 23]]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Output exists; no overwrite: {OUTPUT}")
    model = onnx.load(str(SOURCE))
    assert [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim] == [
        1,
        3,
        1600,
        512,
    ]
    produced = {o for n in model.graph.node for o in n.output}
    assert all(name in produced for name in CUTS), "Expected block outputs not found"
    known = {
        v.name
        for v in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    }
    for name in CUTS:
        if name not in known:
            model.graph.value_info.append(
                helper.make_tensor_value_info(name, TensorProto.FLOAT, [1600, 1024])
            )
    # Supply known boundary shapes directly; do not shape-infer the 1.55GiB full graph.
    extractor = Extractor(model)
    plans = [
        ("vision_0", "hidden_states", [CUTS[0], "deepstack_feature_0"], 0, 5),
        ("vision_1", CUTS[0], [CUTS[1], "deepstack_feature_1"], 6, 11),
        ("vision_2", CUTS[1], [CUTS[2], "deepstack_feature_2"], 12, 17),
        ("vision_3", CUTS[2], ["hidden_states_out", CUTS[3]], 18, 23),
    ]
    OUTPUT.mkdir()
    stages = []
    for label, input_name, outputs, first, last in plans:
        print("Extracting", label, flush=True)
        part = extractor.extract_model([input_name], outputs)
        part.ir_version = model.ir_version
        blocks = {
            int(m.group(1))
            for node in part.graph.node
            if (m := re.search(r"/blocks\.(\d+)/", node.name))
        }
        if blocks != set(range(first, last + 1)):
            raise ValueError(f"Unexpected block set in {label}: {blocks}")
        onnx.checker.check_model(part)
        path = OUTPUT / f"{label}.onnx"
        onnx.save(part, str(path))
        stages.append(
            {
                "name": label,
                "onnx": str(path),
                "input": input_name,
                "outputs": outputs,
                "blocks": [first, last],
                "bytes": path.stat().st_size,
                "input_shape": [1, 3, 1600, 512] if first == 0 else [1600, 1024],
            }
        )
        print(label, f"{path.stat().st_size / 1048576:.2f} MiB", flush=True)
        del part
        gc.collect()
    manifest = {
        "source": str(SOURCE),
        "image_size": [640, 640],
        "dtype": "float32",
        "stages": stages,
        "original_outputs": [
            "hidden_states_out",
            "deepstack_feature_0",
            "deepstack_feature_1",
            "deepstack_feature_2",
        ],
        "pixel_premerge_outputs": CUTS,
        "numerical_comparison": "not_run",
        "pulsar2_compilation": "not_run",
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("MANIFEST", OUTPUT / "manifest.json", flush=True)
    print("Split and static checks complete. Next: compare_split_vision640.py")


if __name__ == "__main__":
    main()
