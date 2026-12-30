# 分词库接口

[lib.rs](lib.rs) 暴露四个 C 接口。调用 `hf_tokenizer_load` 创建分词器，`hf_tokenizer_encode` 编码文本，`hf_tokenizer_string_free` 释放结果字符串，`hf_tokenizer_destroy` 释放句柄。调用方见 [local_frontend.hpp](../../local_frontend.hpp)。

[上一级](../README.md)
