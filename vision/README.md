# 视觉编码器 · 24 层分成 4 段

在仓库根目录执行 `python3 build.py vision`。脚本读取本目录的四份 ONNX、同名 JSON 和[校准包](calib/README.md)，输出 `models/vision_0.axmodel` 至 `vision_3.axmodel`。

## 切在哪里

在第 5、11、17 层的残差相加之后切图。每次编译 6 层，降低峰值内存。切点同时提供像素解码器需要的多层特征。

| 段与配置 | 层号 | 主输出去向 | 额外输出 |
|---|---|---|---|
| [vision_0](vision_0.json) | 0～5 | 第 1 段 | DeepStack 0、第 5 层特征 |
| [vision_1](vision_1.json) | 6～11 | 第 2 段 | DeepStack 1、第 11 层特征 |
| [vision_2](vision_2.json) | 12～17 | 第 3 段 | DeepStack 2、第 17 层特征 |
| [vision_3](vision_3.json) | 18～23 | 语言模型的 400 个图像 token | 第 23 层特征 |

## 如何实现

[官方导出脚本](https://github.com/AXERA-TECH/Qwen3-VL.AXERA/blob/a7c0ba324b5eb1bfb4bd89e73370d5553a08fa3e/model_convert/export.py) 单独导出视觉主干和三路 DeepStack。项目固定图像为 640 × 640，用[兼容改写](patch_vision_ax650_v2.py) 将 Conv3D 展平为 Conv2D，整理 Pow 和 Gemm，再用[切图脚本](split_vision640.py) 提取四段。在主机执行 `bash prepare/run.sh vision` 生成切分图和校准包。

沿用[官方构建入口](https://github.com/AXERA-TECH/Qwen3-VL.AXERA/blob/a7c0ba324b5eb1bfb4bd89e73370d5553a08fa3e/model_convert/build_VE.sh) 调用 Pulsar2。首段接收 U8 RGB，段间传递形状为 1600 × 1024 的 FP32 特征。量化采用 MinMax、SmoothQuant 和 U16 激活规则。

[返回仓库](../README.md) · [上手指南](../上手指南.md)
