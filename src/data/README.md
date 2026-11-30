# Dataset Preparation

## Directory Layout

实验入口以当前工作目录为基准加载数据。运行实验时使用 `src/` 作为工作目录，并按下表组织数据。

| 数据集 | 本地目录（相对仓库根目录） | 加载器所需文件 |
| --- | --- | --- |
| CIFAR-10 | `src/data/cifar-10-batches-py/` | `data_batch_1` 至 `data_batch_5` 和 `test_batch` |
| CIFAR-100 | `src/data/cifar-100-python/` | `train` 和 `test` |
| Tiny-ImageNet | `src/data/tiny-imagenet-200/` | `wnids.txt`、`train/<wnid>/images/`、`val/images/` 和 `val/val_annotations.txt` |

## Dataset Acquisition

CIFAR-10 与 CIFAR-100 使用 Python 版数据归档。CIFAR-100 和 Tiny-ImageNet 可手动解压，也可在 `src/` 目录下运行以下命令完成下载与解压。

```bash
python data/download_datasets.py --only cifar100
python data/download_datasets.py --only tinyimagenet
```

## Data Loading

数据读取与预处理、客户端划分和服务端验证子集的构造分别由 [`datasets.py`](datasets.py)、[`federated.py`](federated.py) 和 [`validation.py`](validation.py) 实现。客户端数量、划分参数与验证子集设置见[实验协议](../../docs/experiments.md)。
