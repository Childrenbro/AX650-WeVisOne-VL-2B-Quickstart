# 语言模型 · 四个七层块和 Post

在仓库根目录执行 `python3 build.py language`。[构建脚本](build.py) 从 [weights](../weights/README.md) 读取权重，生成四个语言块和独立的 `post.axmodel`。

## 为什么每块 7 层

28 层等分为 4 块，减少板端模型切换。每块共享位置和注意力掩码，各层独立维护 K/V 缓存。Post 在每次选择下一个 token 时只处理最后一个有效位置。

| 模型 | 层号 | 输入衔接 |
|---|---|---|
| language_0 | 0～6 | 输入图文嵌入，在第 0、1、2 层输出分别加入三路 DeepStack |
| language_1 | 7～13 | 接收第 6 层 hidden |
| language_2 | 14～20 | 接收第 13 层 hidden |
| language_3 | 21～27 | 接收第 20 层 hidden，输出交给 Post，并保留 OBJ 隐状态 |

## 怎样合并

1. 参考[官方 llm_build2 参数](https://github.com/AXERA-TECH/Qwen3-VL.AXERA/blob/a7c0ba324b5eb1bfb4bd89e73370d5553a08fa3e/model_convert/build_llm.sh)，使用 [Qwen3-VL 单层构图](https://pulsar2-docs.readthedocs.io/zh-cn/latest/)。权重为 S8，层间 hidden 为 BF16。
2. 在编译前取出已量化的单层 Graph。[连接代码](official_graph_merge.py) 为各层端口加前缀并串接 hidden。[DeepStack 加法](official_rne_fast_bridge.py) 采用最近偶数舍入回 BF16。
3. 每块分进程编译 11 组。Decode 每次输入 1 个 token。Prefill 每次输入 128 个，历史长度从 0 到 1152，每组递增 128。
4. [后端适配](official_checkpoint_backend.py) 复用[官方编译与封装函数](https://pulsar2-docs.readthedocs.io/zh-cn/latest/)，按端口名同步排序形状，用共享参数池封装各组。中断时保留 `work/language/`，重跑原命令续编。

[返回仓库](../README.md) · [上手指南](../上手指南.md)
