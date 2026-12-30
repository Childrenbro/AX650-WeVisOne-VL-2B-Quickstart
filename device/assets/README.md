# 板端推理资源

`tokenizer.json` 和 `vocab.bin` 用于文本与 token 转换。`embeddings.bf16.bin` 按 token ID 查询嵌入。`runtime_config.json` 定义特殊 token 和上下文长度。仓库根目录执行 `python3 build.py manifest` 生成 `model_manifest.tsv`，随本目录一起复制到板端。

[上一级](../README.md)
