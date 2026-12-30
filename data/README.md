# 校准图片与目标词

运行 `python prepare/images.py`，从 [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) 的 trainval 集固定抽取 128 张图片。自备数据时把 128 张有使用权的 JPG 或 PNG 放到本目录，在 objects.json 写入图片名与目标词映射，例如 `{"001.jpg":"dog","002.png":"cat"}`。程序按顺序收集 8 张成功检测目标的图片，每张取一个对象。将测试图片单独保留。校准包可以还原图像，仅保存在本机。
