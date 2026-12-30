# AX650-WeVisOne-VL-2B-Quickstart

在 AX650 上用一句目标提示完成图片抠图。示例读取 `livingroom.jpg`，目标为 `sofa`，输出目标框、mask、alpha、透明图片和耗时。

**[首次部署按这份指南操作](上手指南.md)** · [官方实现与项目适配](官方实现与项目适配.md)

![视觉、语言、像素解码器在 AX650 上的连接](architecture.svg)

| 组件 | 如何分块 | 产物 |
|---|---|---|
| [视觉编码器](vision/README.md) | 24 层，每 6 层切分 | 4 个视觉模型 |
| [语言模型](language/README.md) | 28 层，每 7 层合并，另编译 Post | 5 个语言模型 |
| [像素解码器](pixel/README.md) | 融合、粗分割和两级细化 | 5 个像素模型 |

[准备脚本](prepare/README.md) 在本机获取[权重](weights/README.md)、官方代码和[校准图片](data/README.md)。[构建入口](build.py) 调用 Pulsar2 7.0，生成 14 个 axmodel。Linux 主机通过 [serve.py](serve.py) 提供模型文件。[设备程序](device/README.md) 在 AX650 上执行分词、推理和后处理。

公开版使用 Oxford-IIIT Pet 示例校准集。更换图片分布会影响量化范围，实际任务精度以本次生成的模型为准。
