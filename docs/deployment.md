# WeVisOne-VL-2B 在 AX650 上的分块、编译与验证

我们将 **24 层视觉编码器按残差切成 4 段**，将 **28 层语言模型按量化后的计算图合成 4 块，另保留 Post**，再沿粗掩码和细化残差的依赖将 **像素解码器切成 5 段**。板端 C++ 按这个顺序调用 14 份 axmodel。

![14 份模型的输入输出关系](../architecture.svg)

[复现步骤](../上手指南.md) · [官方实现与适配](../官方实现与项目适配.md) · [板端接口](runtime.md) · [完整请求耗时](performance.md)

下文使用 `livingroom.jpg` 和目标词 `sofa`。本段相对 L2 用相同的实际输入比较板端与 FP32 输出。累计相对 L2 从该模块入口开始，两条链各自传递输出。展开各模型的算子图可左右对照改动，蓝色表示官方做法，橙色表示项目适配，灰色表示原链路或共用步骤。

## 1. 视觉编码器 · 在残差出口切图

整图编译的内存峰值较高。我们参考 [AXERA Qwen3-VL 的多输出导出方式](../vision/README.md)，把切点放在像素解码器需要的第 5、11、17、23 层，前三段同时输出语言模型需要的 DeepStack。

1. **改写首层卷积。** 固定输入为 640 × 640。每个卷积窗口正好覆盖一个 patch，将 3 × 2 × 16 × 16 展平为 1536 个通道，权重同步展平，用 1 × 1 Conv2D 完成同一组点积，再恢复输出形状。见[兼容改写](../vision/patch_vision_ax650_v2.py)。
2. **先切图，再配对校准。** 用[切图脚本](../vision/split_vision640.py)保留各段残差和 Merger 输出。同一批 128 张图按样本配对，首段输入 U8 RGB，后续各段使用上一段对应的 FP32 残差特征。采用 MinMax、SmoothQuant 和 U16 激活配置，逐段执行 `pulsar2 build`。
3. **核对分支。** 先比较浮点整图与分段浮点链的最终特征和三路 DeepStack，再让四个模型常驻板端，逐段传递实际输出。

| 模型 | 层号 | 测量输出 | 本段 L2 | 累计 L2 | 旁路累计 L2 |
|---|---|---|---:|---:|---|
| vision_0 | 0～5 | 第 5 层残差 | 2.586% | 2.586% | DeepStack 0 · 1.682% |
| vision_1 | 6～11 | 第 11 层残差 | 2.243% | 8.156% | DeepStack 1 · 3.534% |
| vision_2 | 12～17 | 第 17 层残差 | 2.010% | 7.647% | DeepStack 2 · 4.438% |
| vision_3 | 18～23 | 语言视觉嵌入 | 2.633% | 6.034% | 第 23 层残差 · 7.156% |

第 11 层累计误差升至 8.156%。按元素排序后，最大的 10 项占总平方误差的 84.55%。我们保留全部元素，继续核对下游实际使用的输出。最终语言视觉嵌入与 FP32 参考的余弦相似度为 0.998254。

<details>
<summary>vision_0 · 算子对照</summary>

![vision_0 修改前后算子链路](images/vision_0.svg)

</details>

<details>
<summary>vision_1 · 算子对照</summary>

![vision_1 修改前后算子链路](images/vision_1.svg)

</details>

<details>
<summary>vision_2 · 算子对照</summary>

![vision_2 修改前后算子链路](images/vision_2.svg)

</details>

<details>
<summary>vision_3 · 算子对照</summary>

![vision_3 修改前后算子链路](images/vision_3.svg)

</details>

## 2. 语言模型 · 先逐层量化，再连接计算图

我们沿用 [AXERA llm_build2 单层构图参数](../language/README.md)，在后端编译前取得各层量化图。这样可以减少板端调用次数，同时保留原单层模型的量化边界。

1. **连接七层。** [合图脚本](../language/official_graph_merge.py)为节点、常量和张量加层号前缀，依次连接 hidden。七层共享位置和注意力掩码，每层独立保留 K/V 端口。
2. **保留舍入位置。** 每块 252 个 FC 使用 S8 权重和 BF16 输入输出。QK 的两个输入均为 BF16，PV 的输入为 FP32 和 BF16。首块在第 0、1、2 层输出分别加入三路 DeepStack，使用 FP32 加法，按最近偶数舍入回 BF16。
3. **逐组编译。** [编译后端](../language/official_checkpoint_backend.py)为每个形状组启动独立进程，调用 `compile_graphs` 保存程序和参数池。每块完成 10 组 Prefill 和 1 组 Decode 后，复用参数池，通过 `construct_axmodel` 封装。四块共 44 组，可从已保存的组接续。
4. **单独构建 Post。** [构建入口](../language/build.py)设置 BF16 输入、S8 权重和 `topk=0`。板端取末个有效 token 的 hidden，跳过 Prefill 填充，读取完整词表 logits 后执行 argmax。保留 OBJ hidden 交给像素解码器。

**分块实测**　下表为原七个单层串联到单块的调用耗时，单位 ms，包含调用和搬运。

| 模型 | 层号 | Prefill 合并前 → 后 | Decode 合并前 → 后 |
|---|---|---:|---:|
| language_0 | 0～6 | 240.958 → 81.647 | 40.243 → 35.934 |
| language_1 | 7～13 | 86.790 → 73.427 | 39.775 → 35.656 |
| language_2 | 14～20 | 86.241 → 74.254 | 39.195 → 35.813 |
| language_3 | 21～27 | 85.194 → 72.573 | 36.923 → 36.136 |

**整链核对**　五个模型各加载一次，块间直接传递 NPU 缓冲区，28 层复用 56 份 K/V 缓冲区，每次 Decode 仅写入新增位置。固定输入测试中，720 项 hidden/KV 和 12 次 Post 输出与旧单层串联逐字节一致。相对 FP32，Post logits 累计 L2 在 Prefill 为 12.131%，Decode 为 8.005%，12 次首选 token 全部一致。

<details>
<summary>language_0 · 算子对照</summary>

![language_0 修改前后算子链路](images/language_0.svg)

</details>

<details>
<summary>language_1 · 算子对照</summary>

![language_1 修改前后算子链路](images/language_1.svg)

</details>

<details>
<summary>language_2 · 算子对照</summary>

![language_2 修改前后算子链路](images/language_2.svg)

</details>

<details>
<summary>language_3 · 算子对照</summary>

![language_3 修改前后算子链路](images/language_3.svg)

</details>

<details>
<summary>post · 算子对照</summary>

![post 修改前后算子链路](images/post.svg)

</details>

## 3. 像素解码器 · 分开传递基底与细化残差

按[腾讯解码器的计算顺序](../pixel/README.md)拆出粗分割、半分辨率细化和三个全分辨率子图。参考 [AXERA MobileSAM](https://github.com/AXERA-TECH/MobileSAM.axera/blob/5470f031315a09da3aecaed62c4fc01851c98572/README.md) 准备 8 组配对输入，同组的图像、视觉特征、OBJ hidden 和框来自同一个目标。

[图转换脚本](../pixel/prepare.py)将框预处理放到 CPU。卷积和全连接保留 S8 权重，GroupNorm 从统计到仿射输出使用 FP32，GELU 使用 U16。逐段核对量化图中的实际类型，再用相同输入比较各段输出。

| 模型 | 处理方法 | 测量输出 | 本段 L2 | 累计 L2 |
|---|---|---|---:|---:|
| decoder_0 | 末端动态投影改用 U16 乘法和通道求和，[同步扩大生产端与消费端的共享范围](../pixel/grid.py)，避免截断动态核系数 | 粗掩码 logits | 1.242% | 1.242% |
| decoder_1 | 两条细化路径直接接收粗掩码，移除重复预测，细化到 512 × 512 | 特征 | 3.168% | 5.967% |
| decoder_2a | 融合 RGB 和上一级掩码，分别输出 1024 × 1024 特征及基底 logits | 条件特征 | 4.671% | 5.449% |
| decoder_2b | 单独检查学习分支，残差加法采用 U16 输入、U8 输出 | 首个残差块输出 | 4.165% | 7.518% |
| decoder_2c | 接收 2b 特征，图内将 2a 基底转置一次，两次加法使用 U16 | 最终 logits | 0.027% | 1.304% |

编译时，decoder_1 直接执行 `pulsar2 build`。其余四段先保存量化图，再用对应的 `*_backend.json` 编译。decoder_0 在两步之间更新共享量化范围。

**基底旁路**　2a 的基底直接送入 2c。检查细化分支时，从最终 logits 减去对齐后的实际基底，再比较残差。这样可以看清幅值较小的细化分支对边缘的影响。

<details>
<summary>decoder_0 · 算子对照</summary>

![decoder_0 修改前后算子链路](images/decoder_0.svg)

</details>

<details>
<summary>decoder_1 · 算子对照</summary>

![decoder_1 修改前后算子链路](images/decoder_1.svg)

</details>

<details>
<summary>decoder_2a · 算子对照</summary>

![decoder_2a 修改前后算子链路](images/decoder_2a.svg)

</details>

<details>
<summary>decoder_2b · 算子对照</summary>

![decoder_2b 修改前后算子链路](images/decoder_2b.svg)

</details>

<details>
<summary>decoder_2c · 算子对照</summary>

![decoder_2c 修改前后算子链路](images/decoder_2c.svg)

</details>

## 4. 把三部分接到同一张图上

板端接收实际视觉嵌入与三路 DeepStack，处理 439 个输入 token，执行 11 步自回归 Decode，生成沙发框 `[29, 453, 964, 876]`。像素解码器使用这次生成的框、OBJ hidden 和四路视觉特征。下表比较板端输出与对应 FP32 参考的一致性。

| 验证范围 | 最终 logits 相对 L2 | mask IoU | alpha 平均绝对误差 |
|---|---:|---:|---:|
| 固定像素模块入口，五段串联 | 1.304% | 0.997690 | 0.000909 |
| 14 份模型自由生成，恢复到 640 × 640 后比较 mask 和 alpha | 17.181% | 0.997077 | 0.001378 |

固定相同 token 和框后，整链最终 logits 累计 L2 为 **2.605%**。自由生成对照还包含两条路径生成框的位置差异。定位误差时先固定条件，再用自由生成结果核对最终抠图。

[查看实测图片](../README.md) · [各阶段耗时和内存](performance.md)
