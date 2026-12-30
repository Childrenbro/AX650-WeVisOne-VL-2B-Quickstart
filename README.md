# WeVisOne-VL-2B · AX650 部署

[![CI](https://github.com/Childrenbro/AX650-WeVisOne-VL-2B-Quickstart/actions/workflows/ci.yml/badge.svg)](https://github.com/Childrenbro/AX650-WeVisOne-VL-2B-Quickstart/actions/workflows/ci.yml)

输入一张图片和目标词，AX650 在板端完成目标定位、分割与抠图。Linux 主机提供 14 份模型文件，图像和提示词留在设备上。

**[从零编译到第一张抠图](上手指南.md)** · [三大模块部署与算子对照](docs/deployment.md) · [性能实测](docs/performance.md) · [C++ 接入与接口](docs/runtime.md) · [官方实现与项目适配](官方实现与项目适配.md)

## AX650 实际输出

[腾讯示例图 livingroom.jpg](https://github.com/Tencent/WeVisOne-VL/blob/80ecbdddb9526727c312f2c837d97e0ddf04e01f/demo/examples/images/livingroom.jpg) · 任务 `matting` · 目标 `sofa` · 640 × 640

| 输入 | 目标框 | 分割叠图 | 抠图预览 |
|:---:|:---:|:---:|:---:|
| ![客厅原图](docs/images/input.png) | ![沙发检测框](docs/images/detections.png) | ![沙发分割叠图](docs/images/object_000_segmentation.png) | ![沙发透明度预览](docs/images/object_000_preview.png) |

[透明 PNG](docs/images/object_000_rgba.png) · [二值 mask](docs/images/object_000_mask.png) · [灰度 alpha](docs/images/object_000_alpha.png)

本次单图请求中，四阶段引擎耗时合计 **5.36 秒**，含模型传输、完整性校验和图片保存的端到端耗时 **64.23 秒**。模型传输和校验占总时间约 75%。

## 14 份模型如何协作

![AX650 视觉、语言及像素解码推理链路](architecture.svg)

| 组件 | 分块与精度 | 数量 |
|---|---|---:|
| [视觉编码器](vision/README.md) | 24 层分 4 段，U16 激活 | 4 |
| [语言模型](language/README.md) | 28 层分 4 段，S8 权重、BF16 隐状态，Post 独立 | 5 |
| [像素解码器](pixel/README.md) | 融合、粗分割和细化，S8 权重、U16 激活、局部 FP32 | 5 |

## 从哪里开始

1. **编译模型**　用[准备脚本](prepare/README.md)获取[权重](weights/README.md)和[校准图片](data/README.md)，在 Pulsar2 7.0 容器内运行 `python3 build.py all`。
2. **单图推理**　主机启动 [serve.py](serve.py)，板端按[设备说明](device/README.md)设置图片、任务和目标词。
3. **接入应用**　从 [C++ 主程序](device/wevisone_runtime_local.cpp) 的 `forward()` 查看模型调用顺序与缓存生命周期。

本页图片和计时来自同一次板端实测。公开教程使用 Oxford-IIIT Pet 准备校准数据，校准集与展示模型不同。

[CI](.github/workflows/ci.yml) 在推送和拉取请求时检查语法、配置、文档链接及提交文件。模型编译和设备推理按[上手指南](上手指南.md)单独验收。
