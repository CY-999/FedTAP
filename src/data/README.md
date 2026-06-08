# 数据集目录说明

本目录包含数据集加载代码，也会在本地存放数据集缓存。

GitHub 归档时只应跟踪源码文件，例如 `datasets.py`、`federated.py`、`validation.py` 和 `download_datasets.py`。原始数据集文件应在本地下载或复制，并通过 `.gitignore` 排除。

`src/experiment_config.yaml` 中配置的本地数据集路径包括：

- `src/data/cifar-10-batches-py/`
- `src/data/cifar-100-python/`
- `src/data/tiny-imagenet-200/`
- `src/data/mnist/`
- `src/data/coco/`
