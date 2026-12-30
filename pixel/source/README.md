# 像素解码器输入图

五个 ONNX 对应 0、1、2a、2b、2c。[prepare.py](../prepare.py) 将前两段的接口和运算改写到 `work/pixel/`。后三段直接使用本目录的图。通过 [导出](../../prepare/export_pixel.py) 和[切图](../../prepare/split_pixel.py)生成。输入顺序见[校准目录](../calib/README.md)。

[上一级](../README.md)
