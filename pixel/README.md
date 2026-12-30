# 像素解码器 · 单对象五段细化

主机先执行 `bash prepare/run.sh pixel`，再在容器根项目目录执行 `python3 build.py pixel`。输入为[五个 ONNX](source/README.md) 和[八组配对样本](calib/README.md)，输出为 `models/` 下五个同名 axmodel。

## 为什么这样分

[官方 mask_decoder.py](https://github.com/Tencent/WeVisOne-VL/blob/80ecbdddb9526727c312f2c837d97e0ddf04e01f/wevisone_vl/mask_decoder.py) 先得到粗分割，再将细化残差加回基底。沿此依赖切图，可以复用粗分割结果，并将 1024 × 1024 高分辨率计算拆成三段，降低单次编译的内存需求。

| 段与配置 | 计算内容 | 传给下游 |
|---|---|---|
| [0](decoder_0.json) | 融合 RGB、四层视觉特征、OBJ 隐状态和框特征 | 融合特征、查询向量、粗分割 logits → 1 |
| [1](decoder_1.json) | 直接使用粗分割结果，细化到 512 × 512 | 语义、特征、辅助 logits → 2a |
| [2a](decoder_2a.json) | 构造高分辨率特征与基底 | 特征 → 2b，基底 logits → 2c |
| [2b](decoder_2b.json) | 第一组残差细化 | 更新后的特征 → 2c |
| [2c](decoder_2c.json) | 第二组残差细化，图内转置基底一次并相加 | 最终 logits → 板端 sigmoid 和尺寸恢复 |

## 精度与编译

[图转换](prepare.py) 将框预处理放到 CPU，展开第 0 段 GroupNorm，用 U16 乘法和通道求和完成动态投影。学习权重保留 S8，GELU 使用 U16，GroupNorm 统计和归一化使用 FP32。

通过 [Pulsar2 build](https://pulsar2-docs.readthedocs.io/zh-cn/latest/) 直接编译第 1 段。其余段保存量化图，再用对应的 `*_backend.json` 编译。第 0 段在两步之间[扩大动态 kernel 的范围](grid.py)，同步更新输出与消费端的量化参数，减少截断。

[返回仓库](../README.md) · [上手指南](../上手指南.md)
