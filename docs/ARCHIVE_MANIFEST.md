# 归档清单

本文档用于说明当前项目的归档状态，以及哪些内容建议上传 GitHub、哪些内容建议保留在本地。

## 项目重点

FedTAP 是一种面向鲁棒联邦学习的信任感知时序聚合方法。当前工作区包含 FedTAP 主实现、多种防御基线、后门攻击与 Byzantine 攻击实现、CIFAR-10 rebuttal 补充实验、消融实验、RFA 对比结果，以及绘图和表格生成脚本。

## 建议上传 GitHub 的内容

建议保留以下源码、文档和轻量结果：

- `readme.md`
- `requirements.txt`
- `CIFAR10_FedTAP_Rebuttal_实验补充设置说明.md`
- `FedTAP.pdf`
- `z_cifar10_command.txt`、`z_cifar100_command.txt`、`z_tiny_command.txt`、`plt_command.txt`
- `src/**/*.py`
- `src/experiment_config.yaml`
- `src/scripts/*.sh`
- `src/*.tex`
- `src/plots_final/**`
- `src/plots_alpha/**`
- `src/aplots/**`
- `src/ablation/**/results.json`
- `src/RFA/**/results.json`
- `src/exp_add/**/results.json`
- `src/exp_add/` 下选定的轻量 PDF 图

## 不建议上传 GitHub 的内容

以下内容建议保留在本地，或通过单独的数据/实验产物服务发布：

- 原始数据集：`src/data/cifar-10-batches-py/`、`src/data/cifar-100-python/`、`src/data/tiny-imagenet-200/`、`src/data/mnist/`、`src/data/coco/`
- 完整训练运行目录：`runs*/`、`src/runs*/`、`runs_rebuttal/`、`src/runs_rebuttal/`
- 日志目录与日志文件：`logs*/`、`src/logs*/`、`logs_rebuttal/`、`src/logs_rebuttal/`、`*.log`
- 模型 checkpoint 与二进制数组：`*.pt`、`*.pth`、`*.ckpt`、`*.npy`、`*.npz`
- Python 和编辑器缓存：`__pycache__/`、`.pytest_cache/`、`.mypy_cache/`、`.vscode/`

## 当前 Git 状态中的重要情况

仓库此前跟踪过 CIFAR-10 和 Tiny-ImageNet 的原始数据文件。当前工作区中，这些文件显示为删除状态。对于归档来说，这是合理的方向：最终提交时应包含这些删除记录，使公开仓库不再携带原始数据集。

之前的 `.gitignore` 中有一条 `src/data/*`，范围过宽，可能导致新增的数据加载代码也被忽略。现在已经改为只忽略具体数据集目录，同时保留 `src/data/*.py` 和 `src/data/README.md` 等源码/说明文件。

## 工作内容梳理

本次归档反映的主要工作包括：

- 实现 FedTAP 时序信任聚合，包括参考方向 EMA、偏差打分、信任传播、净化聚合、范数裁剪和收敛阶段保护机制。
- 添加或适配多种鲁棒联邦学习防御基线，包括 FLTrust、FLAME、FLShield、FoolsGold、RFA、TrimmedMean、CoordinateMedian 等。
- 实现 DBA、LGA、ALIE、pure IPM、pure min-max、label flipping、semantic attack、attack-of-the-tails 等攻击设置。
- 增加 CIFAR-10 rebuttal 补充实验，包括 root set size 敏感性、超参数敏感性和 10% client participation 设置。
- 增加结果处理脚本，用于导出 LaTeX 表格和 CSV 摘要。
- 保留轻量最终图表、补充图表和 JSON 摘要，同时排除完整运行目录、日志、checkpoint 和原始数据集。

## 上传前检查建议

上传前建议仔细检查暂存区，确认只包含代码、配置、脚本、文档、LaTeX 表格、选定 PDF 图和轻量 JSON 摘要。不要把原始数据图片、checkpoint 或完整 `runs` / `logs` 目录加入提交。
