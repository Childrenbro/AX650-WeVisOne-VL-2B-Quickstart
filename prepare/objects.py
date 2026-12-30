"""Capture one real object per image with the official WeVisOne engine."""

import json, torch
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
from wevisone_vl.engine import WeVisOneVL


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    out = Path("work/objects")
    out.mkdir(exist_ok=True, parents=True)
    pairs = json.loads(Path("data/objects.json").read_text(encoding="utf8"))
    engine = WeVisOneVL(
        "weights",
        backend="transformers",
        device="cuda:0",
        dtype="float32",
        min_pixels=640 * 640,
        max_pixels=640 * 640,
        attention_implementation="eager",
        decoder_batch_size=1,
    )
    count = 0

    def collect(module, args, kwargs):
        if sample:
            return
        assert tuple(kwargs["grid_hw"]) == (40, 40)
        values = {k: kwargs[k] for k in ["image", "t_seg", "boxes01"]}
        values.update(
            {f"visual_{i}": v for i, v in zip((5, 11, 17, 23), kwargs["visual_features_2d"])}
        )
        sample.update({k: v.detach().float().cpu().numpy().copy() for k, v in values.items()})

    hook = engine.mask_decoder.register_forward_pre_hook(collect, with_kwargs=True)
    try:
        for name, query in pairs.items():
            sample = {}
            with Image.open(Path("data") / name) as im:
                image = (
                    ImageOps.exif_transpose(im)
                    .convert("RGB")
                    .resize((640, 640), Image.Resampling.BICUBIC)
                )
            engine.predict(image, task="matting", query=query, max_new_tokens=256)
            if not sample:
                continue
            np.savez(out / f"{count:02d}.npz", **sample)
            count += 1
            print("Captured", count, "/ 8", flush=True)
            if count == 8:
                return
    finally:
        hook.remove()
    raise SystemExit("Fewer than 8 objects. Add matching image/query pairs to data/objects.json.")


if __name__ == "__main__":
    main()
