# 数据准备

训练入口按当前工作目录读取数据。运行实验前进入 `src/`，并按以下布局准备数据集。

| 数据集 | 本地目录（相对仓库根目录） | 加载器所需文件 |
| --- | --- | --- |
| CIFAR-10 | `src/data/cifar-10-batches-py/` | Python 版归档解压得到的 `data_batch_1` 至 `data_batch_5` 和 `test_batch` |
| CIFAR-100 | `src/data/cifar-100-python/` | Python 版归档解压得到的 `train` 和 `test` |
| Tiny-ImageNet | `src/data/tiny-imagenet-200/` | `wnids.txt`、`train/<wnid>/images/`、`val/images/` 和 `val/val_annotations.txt` |

CIFAR-10 使用发行方提供的 Python 版数据文件。CIFAR-100 和 Tiny-ImageNet 可手动解压，也可在 `src/` 目录下使用下载脚本。

```bash
python data/download_datasets.py --only cifar100
python data/download_datasets.py --only tinyimagenet
```

[datasets.py](datasets.py) 定义读取和预处理，[federated.py](federated.py) 构造客户端划分，[validation.py](validation.py) 构造服务端验证子集。客户端数量、划分参数及验证子集配置见[实验指南](../../docs/experiments.md)。
