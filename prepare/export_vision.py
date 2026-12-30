"""Use AXERA's reference vision classes with the WeVisOne visual weights."""

from pathlib import Path
import sys, os, torch
from safetensors import safe_open
from transformers import AutoConfig
from calibrate import packed, photos

sys.path.insert(0, str(Path("external/Qwen3-VL.AXERA/model_convert").resolve()))
from modeling_qwen3_vl_export import Qwen3VLVisionModelInfer, Qwen3VLVisionModelExport


def main():
    torch.set_num_threads(4)
    cfg = AutoConfig.from_pretrained("weights", local_files_only=True).vision_config
    cfg._attn_implementation = "eager"
    x = (
        torch.from_numpy(packed(photos()[0]).copy())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .contiguous()
        / 127.5
        - 1
    )
    folder = Path("work/vision")
    folder.mkdir(parents=True, exist_ok=True)
    output = Path("vision/wevisone_vision_640.onnx").resolve()
    prefix = "model.visual."
    with safe_open("weights/model.safetensors", framework="pt", device="cpu") as f:
        state = {k[len(prefix) :]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    os.chdir(folder)
    # The official classes exchange the position tensors through the current directory.
    with torch.no_grad():
        net = Qwen3VLVisionModelInfer(cfg).float().eval()
        net.load_state_dict(state)
        net.forward_image(x, torch.tensor([[1, 40, 40]], dtype=torch.int64))
        del net
        net = Qwen3VLVisionModelExport(cfg).float().eval()
        net.load_state_dict(state)
        del state
        net.forward = net.forward_image
        torch.onnx.export(
            net,
            (x,),
            str(output),
            opset_version=16,
            dynamo=False,
            input_names=["hidden_states"],
            output_names=["hidden_states_out"] + [f"deepstack_feature_{i}" for i in range(3)],
        )


if __name__ == "__main__":
    main()
