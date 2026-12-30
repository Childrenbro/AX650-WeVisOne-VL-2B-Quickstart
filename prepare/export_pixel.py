from pathlib import Path
import torch
from torch import nn
from wevisone_vl.config import Qwen3VLSegConfig
from wevisone_vl.mask_decoder import WeVisOneMaskDecoder
import numpy as np

ROOT = Path("work/export")
ROOT.mkdir(exist_ok=True, parents=True)
INPUTS = ["image", "visual_5", "visual_11", "visual_17", "visual_23", "t_seg", "boxes01"]
OUTPUTS = ["mask_logits", "mask_logits_aux", "mask_logits_coarse"]


class FixedDecoder(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, image, v5, v11, v17, v23, t_seg, boxes01):
        result = self.decoder.decode(image, [v5, v11, v17, v23], t_seg, boxes01, (40, 40))
        return tuple(result[n] for n in OUTPUTS)


class CenteredGroupNorm(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.groups = original.num_groups
        self.eps = original.eps
        self.weight = nn.Parameter(original.weight.detach().clone())
        self.bias = nn.Parameter(original.bias.detach().clone())

    def forward(self, x):
        grouped = x.reshape(x.shape[0], self.groups, -1)
        # Equal-sized blocks preserve the mean; reduce short axes in two stages.
        blocks = grouped.reshape(x.shape[0], self.groups, -1, 256)
        mean = blocks.mean(dim=-1).mean(dim=-1, keepdim=True)
        centered = grouped - mean
        squares = (centered * centered).reshape(x.shape[0], self.groups, -1, 256)
        variance = squares.mean(dim=-1).mean(dim=-1, keepdim=True)
        y = (centered / torch.sqrt(variance + self.eps)).reshape(x.shape)
        return y * self.weight[None, :, None, None] + self.bias[None, :, None, None]


def main():
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    checkpoint = torch.load(Path("weights/mask_decoder.pt"), map_location="cpu", weights_only=True)
    cfg = Qwen3VLSegConfig.from_dict(checkpoint["cfg"])
    decoder = WeVisOneMaskDecoder([1024] * 4, 2048, cfg).float().eval()
    decoder.load_state_dict(checkpoint["state_dict"], strict=True)
    replacements = []
    for name, module in list(decoder.highres_refine.named_modules()):
        if isinstance(module, torch.nn.GroupNorm):
            parent_name, _, child = name.rpartition(".")
            parent = (
                decoder.highres_refine.get_submodule(parent_name)
                if parent_name
                else decoder.highres_refine
            )
            setattr(parent, child, CenteredGroupNorm(module))
            replacements.append("highres_refine." + name)
    assert len(replacements) == 20, len(replacements)
    model = FixedDecoder(decoder).eval()

    with np.load("work/objects/00.npz") as data:
        values = tuple(torch.from_numpy(data[n]) for n in INPUTS)
    path = ROOT / "pixel_decoder_1obj_blocked.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
            values,
            str(path),
            input_names=INPUTS,
            output_names=OUTPUTS,
            opset_version=16,
            do_constant_folding=True,
            dynamo=False,
        )


if __name__ == "__main__":
    main()
