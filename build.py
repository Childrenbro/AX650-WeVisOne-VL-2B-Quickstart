"""Build from the project root with the Python environment supplied by Pulsar2."""

from pathlib import Path
import hashlib, json, os, shutil, signal, subprocess, sys, time

models = Path("models")
work = Path("work")
names = [f"vision_{i}" for i in range(4)] + [f"language_{i}" for i in range(4)] + ["post"]
pixel = ["decoder_" + i for i in ("0", "1", "2a", "2b", "2c")]


def run(*args):
    subprocess.run([sys.executable, "-u", *args], check=True)


def compile_model(name, source, config, folder, export=False):
    folder.mkdir(exist_ok=True, parents=True)
    cmd = [
        "pulsar2",
        "build",
        "--input",
        str(source),
        "--config",
        str(config),
        "--output_dir",
        str(folder),
        "--output_name",
        name + ".axmodel",
        "--target_hardware",
        "AX650",
        "--npu_mode",
        "NPU3",
    ]
    print(" ".join(cmd), flush=True)
    if not export:
        subprocess.run(cmd, check=True)
        (folder / (name + ".axmodel")).replace(models / (name + ".axmodel"))
        return
    import onnx

    q = folder / "quant"
    marker = folder / "export.ready"
    if marker.exists():
        return
    os.environ["PYTHONUNBUFFERED"] = "1"
    log = folder / "compile.log"
    with log.open("w") as out:
        child = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                ended = child.poll() is not None
                if "quant.axmodel export success:" in log.read_text(errors="replace"):
                    try:
                        onnx.load(q / "quant_axmodel.onnx")
                        json.loads((q / "quant_axmodel.json").read_text())
                        if (q / "quant_axmodel.data").stat().st_size:
                            break
                    except Exception:
                        if ended:
                            raise
                if ended:
                    raise RuntimeError(f"See {log}")
                time.sleep(1)
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait()
    marker.touch()


def build_pixel():
    run("pixel/prepare.py")
    inputs = {
        "decoder_0": work / "pixel/decoder_0_integer_projection.onnx",
        "decoder_1": work / "pixel/decoder_1_inherited_coarse.onnx",
    }
    for name in pixel:
        if (models / (name + ".axmodel")).exists():
            continue
        source = inputs.get(name, Path("pixel/source") / (name + ".onnx"))
        base = work / "pixel" / name
        compile_model(name, source, f"pixel/{name}.json", base / "front", name != "decoder_1")
        if name == "decoder_1":
            continue
        q = base / "front/quant"
        if name == "decoder_0":
            original = q / "initial.onnx"
            graph = q / "quant_axmodel.onnx"
            if not original.exists():
                shutil.copyfile(graph, original)
            shutil.copyfile(original, graph)
            run("pixel/grid.py", q)
        compile_model(
            name, q / "quant_axmodel.onnx", f"pixel/{name}_backend.json", base / "backend"
        )


def manifest():
    rows = []
    for key in names + pixel:
        path = models / (key + ".axmodel")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        rows.append(f"{key}\t{path.stat().st_size}\t{digest}\n")
    Path("device/assets/model_manifest.tsv").write_text("".join(rows))
    print("14 models ready. Copy device to AX650.")


if __name__ == "__main__":
    models.mkdir(exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage not in {"vision", "language", "pixel", "manifest", "all"}:
        sys.exit("vision | language | pixel | manifest | all")
    if stage != "manifest":
        sdk = Path(shutil.which("pulsar2") or sys.exit("Activate Pulsar2 7.0")).resolve().parent
        os.environ["PYTHONPATH"] = os.pathsep.join([str(sdk), os.getenv("PYTHONPATH", "")])
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = "4"
    if stage in ("vision", "all"):
        for name in names[:4]:
            if not (models / (name + ".axmodel")).exists():
                compile_model(name, f"vision/{name}.onnx", f"vision/{name}.json", work / name)
    if stage in ("language", "all"):
        run("language/build.py")
    if stage in ("pixel", "all"):
        build_pixel()
    if stage in ("manifest", "all"):
        manifest()
