"""Run on AX650: python3 run_image.py config.json"""

import sys, json, time, re, csv, subprocess, datetime, traceback, shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def main():
    start = time.perf_counter()
    home = Path(__file__).resolve().parent
    c = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else home / "config.json").read_text())
    c.setdefault("model_port", 19146)
    c.setdefault("asset_dir", str(home / "assets"))
    c.pop("resource_server", None)
    c.setdefault("output_root", str(home.parent / "wevisone_results"))
    source = Path(c["image_path"]).expanduser().resolve()
    task = c["task"].strip().lower()
    c["task"] = task
    image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    w, h = image.size
    out = Path(c.get("output_root", str(home / "results"))) / datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    out.mkdir(parents=True)
    images = out / "images"
    images.mkdir()
    raw = out / "runtime"
    raw.mkdir()
    print("Inference output: " + str(out), file=sys.stderr, flush=True)
    image.save(images / "input.png")
    np.asarray(image.resize((640, 640), Image.Resampling.BICUBIC)).tofile(out / "rgb640.bin")
    c["image_size"] = [w, h]
    (out / "config.json").write_text(json.dumps(c, ensure_ascii=False, indent=2))
    result = dict(
        status="error",
        image_path=str(source),
        task=task,
        query=c.get("query", ""),
        original_size=[w, h],
        output_directory=str(out),
        inference_device="AX650",
        preprocessing="RGB; resize to fixed 640x640; restore results to original size",
        objects=[],
        files={},
    )
    try:
        command = [
            c.get("runtime_binary", str(home / "wevisone_runtime")),
            c["model_server"],
            str(c["model_port"]),
            str(raw),
            str(out / "config.json"),
            str(out / "rgb640.bin"),
        ]
        with (out / "runtime.log").open("w") as log:
            run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if run.returncode:
            raise RuntimeError(f"AX650 inference failed ({run.returncode}); see {out}/runtime.log")
        preparation = json.loads((raw / "frontend/preparation.json").read_text())
        (out / "preparation.json").write_text(json.dumps(preparation, ensure_ascii=False, indent=2))
        result["preparation_device"] = "AX650"
        result["network_scope"] = "axmodel_files_only"
        result["frontend_files"] = {
            n: str(raw / "frontend" / n)
            for n in [
                "prompt_ids.bin",
                "prompt_positions.bin",
                "prompt_embeddings.bin",
                "chat_template.txt",
            ]
        }
        response = (raw / "language/response.txt").read_text()
        result["response"] = response
        result["prompt"] = preparation["prompt"]
        result["stop_reason"] = (raw / "language/stop_reason.txt").read_text()
        result["generated_tokens"] = np.fromfile(
            raw / "language/generated_ids.bin", dtype="<u4"
        ).tolist()
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        # Boxes belong to the immediately preceding ref, not every numeric token in the response.
        label = ""
        boxes = []
        points = []
        for match in re.finditer(
            r"<ref>(.*?)</ref>|<box>(.*?)(?:</box>|$)|<point>(.*?)(?:</point>|$)", response, re.S
        ):
            if match[1] is not None:
                label = match[1]
                continue
            if match[2] is not None:
                for group in re.split(r"<OBJ>|,", match[2]):
                    values = [int(x) for x in re.findall(r"<(\d{1,4})>", group)]
                    for i in range(0, len(values) - 3, 4):
                        v = values[i : i + 4]
                        if not all(0 <= x <= 1000 for x in v) or v[2] <= v[0] or v[3] <= v[1]:
                            continue
                        b = [v[0] * w / 1000, v[1] * h / 1000, v[2] * w / 1000, v[3] * h / 1000]
                        boxes.append(
                            dict(label=label, box_xyxy=b, box_normalized=[x / 1000 for x in v])
                        )
                        draw.rectangle(b, outline=(0, 220, 50), width=3)
                        draw.text((b[0], max(0, b[1] - 14)), label or task, fill=(0, 220, 50))
            else:
                values = [int(x) for x in re.findall(r"<(\d{1,4})>", match[3])]
                for i in range(0, len(values) - 1, 2):
                    x, y = values[i] * w / 1000, values[i + 1] * h / 1000
                    points.append(dict(label=label, point_xy=[x, y]))
                    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(0, 220, 50))
        result["boxes"] = boxes
        result["points"] = points
        result["count"] = len(points) if points else len(boxes)
        annotated.save(images / "detections.png")
        count = int((raw / "object_count.txt").read_text())
        for i in range(count):
            folder = raw / "objects" / str(i)
            alpha = np.fromfile(folder / "alpha640.bin", dtype="<f4").reshape(640, 640)
            if (w, h) != (640, 640):
                full = np.fromfile(folder / "alpha1024.bin", dtype="<f4").reshape(1024, 1024)
                sy = np.clip((np.arange(h, dtype="float32") + 0.5) * (1024 / h) - 0.5, 0, 1023)
                sx = np.clip((np.arange(w, dtype="float32") + 0.5) * (1024 / w) - 0.5, 0, 1023)
                y0 = sy.astype("int32")
                x0 = sx.astype("int32")
                wy = (sy - y0)[:, None]
                wx = (sx - x0)[None, :]
                y1 = np.minimum(y0 + 1, 1023)
                x1 = np.minimum(x0 + 1, 1023)
                alpha = (full[y0[:, None], x0] * (1 - wx) + full[y0[:, None], x1] * wx) * (
                    1 - wy
                ) + (full[y1[:, None], x0] * (1 - wx) + full[y1[:, None], x1] * wx) * wy
            alpha = np.clip(alpha, 0, 1)
            mask = alpha > 0.5
            prefix = f"object_{i:03d}"
            Image.fromarray(np.rint(alpha * 255).astype("uint8")).save(
                images / f"{prefix}_alpha.png"
            )
            Image.fromarray(mask.astype("uint8") * 255).save(images / f"{prefix}_mask.png")
            rgba = image.copy()
            rgba.putalpha(Image.fromarray(np.rint(alpha * 255).astype("uint8")))
            rgba.save(images / f"{prefix}_rgba.png")
            rgb = np.asarray(image).astype("float32")
            overlay = rgb.copy()
            overlay[mask] = 0.55 * rgb[mask] + 0.45 * np.array([0, 210, 80])
            Image.fromarray(np.rint(overlay).astype("uint8")).save(
                images / f"{prefix}_segmentation.png"
            )
            yy, xx = np.indices((h, w))
            checker = np.where(((xx // 20 + yy // 20) % 2)[..., None], 220, 180)
            preview = rgb * alpha[..., None] + checker * (1 - alpha[..., None])
            Image.fromarray(np.rint(preview).astype("uint8")).save(images / f"{prefix}_preview.png")
            b = np.fromfile(folder / "box01.bin", dtype="<f4").tolist()
            result["objects"].append(
                dict(
                    index=i,
                    box_normalized=b,
                    foreground_pixels=int(mask.sum()),
                    files={
                        k: str(images / f"{prefix}_{k}.png")
                        for k in ["alpha", "mask", "rgba", "segmentation", "preview"]
                    },
                )
            )
            np.save(images / f"{prefix}_alpha.npy", alpha.astype("float32"))
            result["objects"][-1]["files"]["alpha_float32"] = str(images / f"{prefix}_alpha.npy")

        def rows(name):
            with (raw / name).open() as f:
                return list(csv.DictReader(f))

        loading = rows("loading.csv")
        stages = rows("stages.csv")
        steps = rows("language_steps.csv")
        result["timing_ms"] = dict(
            model_transfer=sum(float(r["network_ms"]) for r in loading),
            model_sha256=sum(float(r["sha_ms"]) for r in loading),
            model_sdk_load=sum(float(r["handle_ms"]) + float(r["context_ms"]) for r in loading),
            vision_engine=sum(
                float(r["engine_ms"]) for r in stages if r["stage"].startswith("vision")
            ),
            pixel_engine=sum(
                float(r["engine_ms"]) for r in stages if r["stage"].startswith("decoder")
            ),
            language_prefill_engine=sum(
                sum(float(r[f"block{i}_ms"]) for i in range(4)) + float(r["post_ms"])
                for r in steps
                if r["mode"] == "prefill"
            ),
            language_decode_engine=sum(
                sum(float(r[f"block{i}_ms"]) for i in range(4)) + float(r["post_ms"])
                for r in steps
                if r["mode"] == "decode"
            ),
        )
        result["timing_ms"]["frontend_total"] = json.loads(
            (raw / "resource_scope.json").read_text()
        )["frontend_total_ms"]
        result["timing_ms"]["frontend_breakdown"] = preparation["timing_ms"]
        result["loaded_models"] = [r["model"] for r in loading]
        result["files"] = {
            "images_directory": str(images),
            "runtime_log": str(out / "runtime.log"),
            "loading_csv": str(raw / "loading.csv"),
            "language_steps_csv": str(raw / "language_steps.csv"),
        }
        result["status"] = "ok"
        result["notes"] = [
            "No labeled ground truth supplied: accuracy/IoU against ground truth cannot be computed."
        ]
        if task in ["matting", "segmentation"] and not count:
            result["notes"].append("Model emitted no OBJ tokens; no masks were produced.")
        if result["stop_reason"] != "eos":
            result["notes"].append("Generation reached max_new_tokens; response may be incomplete.")
        if not c.get("keep_raw", False):
            for folder in [raw / "preprocess", raw / "objects"]:
                if folder.exists():
                    shutil.rmtree(folder)
            (out / "rgb640.bin").unlink(missing_ok=True)
    except Exception as e:
        result["error"] = str(e)
        traceback.print_exc()
    finally:
        result.setdefault("timing_ms", {})["total_wall"] = 1000 * (time.perf_counter() - start)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        (out / "result.json").write_text(text)
        print(text, flush=True)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
