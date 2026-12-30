import shutil, struct
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

dest = Path("device/assets")
dest.mkdir(exist_ok=True, parents=True)
shutil.copyfile("weights/tokenizer.json", dest / "tokenizer.json")
shutil.copyfile("external/WeVisOne-VL/demo/examples/images/livingroom.jpg", "device/livingroom.jpg")
with safe_open("weights/model.safetensors", framework="pt", device="cpu") as f:
    table = f.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
assert tuple(table.shape) == (152680, 2048)
table.view(torch.uint16).numpy().astype("<u2", copy=False).tofile(dest / "embeddings.bf16.bin")
tokenizer = AutoTokenizer.from_pretrained("weights", local_files_only=True)
direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
inverse = {chr(x): x for x in direct}
for i, x in enumerate(b for b in range(256) if b not in direct):
    inverse[chr(256 + i)] = x
special = set(tokenizer.all_special_ids)
with (dest / "vocab.bin").open("wb") as out:
    for i in range(152680):
        word = tokenizer.convert_ids_to_tokens(i) or ""
        piece = (
            word.encode()
            if i in special or any(c not in inverse for c in word)
            else bytes(inverse[c] for c in word)
        )
        out.write(struct.pack("<I", len(piece)) + piece)
