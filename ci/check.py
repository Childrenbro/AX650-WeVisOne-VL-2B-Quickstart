"""Offline checks for the tracked quickstart files. Requires Python 3.11+."""
import ast
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
files = {root / name for name in paths if name}
errors = []
blocked = {".axmodel", ".onnx", ".safetensors", ".pt", ".pth", ".tar", ".bin", ".so", ".npy", ".npz", ".log", ".pem", ".key"}
for f in sorted(files):
    name = f.relative_to(root).as_posix()
    if (f.is_symlink() or f.suffix.lower() in blocked or f.name == ".env"
            or name == "device/config.json" or name.startswith(("external/", "work/", "models/", "device/results/"))
            or (name.startswith(("data/", "weights/")) and f.name != "README.md")):
        errors.append(f"{name}: local artifact")
        continue
    try:
        if f.suffix == ".py":
            ast.parse(f.read_text(encoding="utf-8"), filename=name)
        elif f.suffix == ".json":
            json.loads(f.read_text(encoding="utf-8"))
        elif f.suffix == ".svg":
            ET.parse(f)
        elif f.suffix == ".md":
            for link in re.findall(r"\]\(([^)]+)\)", f.read_text(encoding="utf-8")):
                url = urlsplit(link)
                if url.scheme or not url.path:
                    continue
                target = (f.parent / unquote(url.path)).resolve()
                if target not in files:
                    errors.append(f"{name}: unresolved link {link}")
        elif f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            if f.parent != root / "docs/images" or f.suffix != ".png":
                errors.append(f"{name}: unexpected image")
                continue
            data = f.read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("expected PNG")
            pos = 8
            while pos < len(data):
                kind = data[pos+4:pos+8]
                if kind in {b"eXIf", b"tEXt", b"iTXt", b"zTXt"}:
                    raise ValueError("image metadata requires review")
                pos += 12 + int.from_bytes(data[pos:pos+4], "big")
    except (ValueError, OSError, SyntaxError, ET.ParseError) as exc:
        errors.append(f"{name}: {exc}")
if errors:
    sys.exit("\n".join(errors))
print(f"Checked {len(files)} tracked files.")
