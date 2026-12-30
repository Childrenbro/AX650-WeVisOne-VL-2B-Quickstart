# AX650 板端程序

在主机执行 `bash prepare/run.sh device`。完成模型编译并生成清单后，执行 `bash prepare/pack_device.sh`，将 `work/board` 复制到设备。进入该目录，执行 `bash build.sh` 编译 [C++ 运行器](wevisone_runtime_local.cpp)。修改 板端 config.json（[模板](config.example.json)） 中的主机地址、图片、任务和目标，再执行 `python3 run_image.py config.json`。输出保存在 `results/` 下。详见[上手指南](../上手指南.md)。

[上一级](../README.md)
