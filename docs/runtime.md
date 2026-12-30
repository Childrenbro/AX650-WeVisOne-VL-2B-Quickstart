# C++ 推理与应用接入

[运行器](../device/wevisone_runtime_local.cpp) 的 `main()` 初始化设备和本地资源，`forward()` 串起视觉、语言和像素三个阶段。`language()` 管理生成循环和 KV Cache。

```mermaid
flowchart TD
    A[RGB 图像] --> B[vision_0 至 vision_3]
    T[提示词与词嵌入] --> C[四个语言块]
    B -->|图像 token 和 DeepStack| C
    C --> D[Post 选词]
    D -->|继续生成| C
    D -->|目标框| E[decoder_0]
    C -->|OBJ 隐状态| E
    B -->|四层特征| E
    A --> E
    E --> F[decoder_1] --> G[decoder_2a]
    G -->|特征| H[decoder_2b]
    G -->|基底 logits| I[decoder_2c]
    H --> I --> J[alpha 与 mask]
```

## 关键接口

| 边界 | 数据与布局 | 处理规则 |
|---|---|---|
| 图片 → 视觉 | U8，1 × 1600 × 512 × 3 | 将 640 × 640 RGB 按 patch 顺序打包 |
| 视觉 → 语言 | 主特征和三组 DeepStack，各 400 × 2048 | 主特征转 BF16 替换图像占位符，三组特征在第 0、1、2 层后分别相加 |
| 视觉 → 像素 | 第 5、11、17、23 层，每组 FP32，1 × 1024 × 40 × 40 | 还原空间顺序并转 NCHW |
| 语言 → Post | 最后一个有效位置的 2048 维 BF16 向量 | 输出 152680 个词表分数 |
| 语言 → 像素 | 每个目标一个 2048 维向量与一个归一化框 | 消费 OBJ 后保存第 27 层输出，按生成顺序配对 |
| 2a、2b → 2c | 基底 1 × 1024 × 1024，特征 1 × 1024 × 1024 × 48 | 2a 基底保留到 2c，在图内转置并加上细化残差 |

## 模型与缓存生命周期

1. 视觉四段加载后依次执行。保存语言和像素需要的特征，释放视觉句柄。
2. 语言阶段保留四个块与 Post。28 层各分配 K、V 两个缓冲区，切换形状组时复用。Prefill 每组最多 128 个 token，末组只写有效行。Decode 每步追加一行。
3. 释放语言模型和缓存。检测任务直接返回目标框，分割和抠图任务逐个对象调用五个像素模型。输出 logits 经 sigmoid 后恢复到原图尺寸，alpha 大于 0.5 的像素进入 mask。

## 中控接入

先通过 [run_image.py](../device/run_image.py) 接入。为每次请求写独立配置，指定 `image_path`、`task`、`query` 和 `output_root`。在设备程序目录启动子进程，分别读取标准输出 JSON 和标准错误日志。

```bash
python3 run_image.py config.json > response.json 2> device.log
```

检查退出码、`status` 和 `objects`。结果路径在 `files` 和各对象的 `files` 下。直接集成 C++ 时，调用方还需承担 [Python 入口](../device/run_image.py) 中的图片解码、尺寸恢复和文件导出。

## 常见问题

| 现象 | 先检查 |
|---|---|
| 模型请求失败 | 主机服务是否运行，板端 IP 是否与启动参数一致，端口是否可达 |
| 模型校验失败 | 在同一批模型上运行 `python3 build.py manifest`，重新打包并同步设备资源 |
| 有文本但没有抠图 | 核对任务是否为 `matting`、响应中是否有 OBJ、生成是否提前达到长度上限 |
| 模型加载失败 | 查看 `runtime.log` 的阶段名和对应 CMM 快照，确认并发业务的占用 |
