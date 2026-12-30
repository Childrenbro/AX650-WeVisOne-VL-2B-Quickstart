"""Prepare a deterministic local example using Oxford-IIIT Pet."""

from pathlib import Path
import json, random
from PIL import ImageOps
from torchvision.datasets import OxfordIIITPet

data = Path("data")
data.mkdir(exist_ok=True)
dataset = OxfordIIITPet(
    "work/datasets", split="trainval", target_types="binary-category", download=True
)
pairs = {}
for i, index in enumerate(random.Random(42).sample(range(len(dataset)), 128)):
    im, label = dataset[index]
    filename = f"pet_{i:03d}.png"
    x = ImageOps.exif_transpose(im).convert("RGB")
    x.info.clear()
    x.save(data / filename)
    pairs[filename] = dataset.bin_classes[label].lower()
(data / "objects.json").write_text(json.dumps(pairs, indent=2), encoding="utf8")
