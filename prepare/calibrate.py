"""Create numbered, paired tar files from local data. Run from repository root."""

from pathlib import Path
from contextlib import ExitStack
import io, math, tarfile, sys
import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort


def photos():
    return sorted(
        p for p in Path("data").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )


def packed(path):
    with Image.open(path) as im:
        x = np.asarray(
            ImageOps.exif_transpose(im).convert("RGB").resize((640, 640), Image.Resampling.BICUBIC)
        )
    x = x.reshape(20, 2, 16, 20, 2, 16, 3).transpose(0, 3, 1, 4, 2, 5, 6)
    return np.repeat(x.reshape(1600, 1, 256, 3), 2, axis=1).reshape(1600, 512, 3)


def add(tar, i, x, png=False):
    b = io.BytesIO()
    if png:
        Image.fromarray(x).save(b, "PNG")
    else:
        np.save(b, np.ascontiguousarray(x), allow_pickle=False)
    item = tarfile.TarInfo(f"sample_{i:04d}." + ("png" if png else "npy"))
    item.size = b.tell()
    b.seek(0)
    tar.addfile(item, b)


def session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(path), sess_options=o, providers=["CPUExecutionProvider"])


def vision():
    paths = photos()[:128]
    if len(paths) != 128:
        raise ValueError("Place 128 images in data/")
    dest = Path("vision/calib")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest / "vision_0.tar", "w") as out:
        for i, p in enumerate(paths):
            add(out, i, packed(p), True)
    for j in range(3):
        print("Vision calibration", j + 1, flush=True)
        s = session(f"vision/vision_{j}.onnx")
        output = f"/blocks.{6 * j + 5}/Add_1_output_0"
        with (
            tarfile.open(dest / f"vision_{j}.tar") as inp,
            tarfile.open(dest / f"vision_{j + 1}.tar", "w") as out,
        ):
            for i, m in enumerate(inp):
                b = io.BytesIO(inp.extractfile(m).read())
                if j == 0:
                    x = np.asarray(Image.open(b), dtype=np.float32)
                    x = ((x - 127.5) / 127.5).transpose(2, 0, 1)[None]
                else:
                    x = np.load(b, allow_pickle=False)
                y = s.run([output], {s.get_inputs()[0].name: np.ascontiguousarray(x)})[0]
                add(out, i, y)
        del s


def pixel():
    source = Path("pixel/source")
    host = session("work/export/stages/host_fourier.onnx")
    stages = {k: session(source / f"decoder_{k}.onnx") for k in ("0", "1", "2a", "2b", "2c")}
    with ExitStack() as stack:
        files = {}
        for k, s in stages.items():
            dest = Path("pixel/calib") / ("decoder_" + k)
            dest.mkdir(exist_ok=True, parents=True)
            for i, v in enumerate(s.get_inputs()):
                name = (
                    "boxes"
                    if k == "0" and i == 6
                    else f"input_{6 if k == '0' and i == 7 else i:02d}"
                )
                files[k, i] = stack.enter_context(tarfile.open(dest / (name + ".tar"), "w"))
        for idx in range(8):
            print("Pixel calibration", idx + 1, flush=True)
            with np.load(f"work/objects/{idx:02d}.npz", allow_pickle=False) as z:
                feed = dict(z)
            b = feed["boxes01"][0]
            for axis, key in enumerate(("box_log_width", "box_log_height")):
                feed[key] = np.array(
                    [math.log(max(float(b[axis + 2] - b[axis]), 1e-6))], dtype=np.float32
                )
            feed[host.get_outputs()[0].name] = host.run(
                None, {v.name: feed[v.name] for v in host.get_inputs()}
            )[0]
            for k, s in stages.items():
                inputs = {v.name: feed[v.name] for v in s.get_inputs()}
                for i, x in enumerate(inputs.values()):
                    add(files[k, i], idx, x)
                if k != "2c":
                    feed.update(zip([v.name for v in s.get_outputs()], s.run(None, inputs)))
            del feed, inputs


if __name__ == "__main__":
    {"vision": vision, "pixel": pixel}[sys.argv[1]]()
