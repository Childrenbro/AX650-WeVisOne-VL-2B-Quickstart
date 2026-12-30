# decoder_0 校准输入

每个包包含 8 份样本。表格顺序对应[编译配置](../../decoder_0.json)中的输入顺序。

| 输入包 | 张量 |
|---|---|
| `input_00.tar` | `image` |
| `input_01.tar` | `visual_5` |
| `input_02.tar` | `visual_11` |
| `input_03.tar` | `visual_17` |
| `input_04.tar` | `visual_23` |
| `input_05.tar` | `t_seg` |
| `input_06.tar` | `box_fourier` |
| `input_07.tar（生成）` | `box_cxcywh` |

[prepare.py](../../prepare.py) 从 `boxes.tar` 读取原始框，计算中心坐标和宽高，将第八个输入包写入 `work/pixel/`。

[返回校准目录](../README.md)
