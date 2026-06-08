# FedTAP：面向鲁棒联邦学习的信任感知时序聚合方法

本仓库包含 **FedTAP** 的实现与实验工具。FedTAP 是一种面向后门攻击和 Byzantine 攻击的鲁棒联邦学习聚合方法。当前代码库包含攻击实现、防御基线、FedTAP 变体、实验运行脚本、结果处理脚本，以及用于论文和 rebuttal 的轻量结果产物。

## 仓库内容

- FedTAP 核心实现：`src/defenses/FedTAP.py` 和 `src/defenses/__FedTAP.py`
- 防御基线：FedAvg、FLTrust、FLAME、FLShield、FoolsGold、RFA、TrimmedMean、CoordinateMedian 等，位于 `src/defenses/`
- 攻击实现：DBA、LGA、ALIE、pure IPM、pure min-max、label flipping、semantic attack、attack-of-the-tails 等，位于 `src/attacks/`
- 模型与评估：ResNet、ViT、SimpleCNN、准确率、ASR、checkpoint、BN calibration 等工具
- 实验入口：`src/run_experiment.py` 和 `src/run_cifar10_rebuttal.py`
- 结果处理与绘图：`src/process_*.py` 和 `src/plot_*.py`
- 轻量归档结果：LaTeX 表格、JSON 摘要、论文/补充实验 PDF 图

## 目录结构

```text
src/
  attacks/              攻击方法实现
  data/                 数据集加载与联邦划分工具
  defenses/             FedTAP 与防御基线
  evaluation/           准确率、ASR 与防御指标
  models/               CNN、ResNet、ViT 模型
  utils/                日志、checkpoint、BN calibration 工具
  run_experiment.py     主实验入口
  run_cifar10_rebuttal.py
                        CIFAR-10 rebuttal 实验任务生成脚本
  process_*.py          结果聚合与表格生成脚本
  plot_*.py             绘图脚本
  plots_final/          论文最终图表
  plots_alpha/          alpha 敏感性图表
  aplots/               补充实验图表
  ablation/             消融实验轻量 JSON 结果
  RFA/                  RFA 对比实验轻量 JSON 结果
  exp_add/              额外分析实验轻量结果
```

## 环境配置

依赖见 `requirements.txt`。完整实验建议使用支持 CUDA 的 PyTorch 环境。

原始数据集不随 GitHub 仓库归档。请根据 `src/experiment_config.yaml` 中的路径，将数据集放在本地 `src/data/` 下，例如：

- `src/data/cifar-10-batches-py/`
- `src/data/cifar-100-python/`
- `src/data/tiny-imagenet-200/`
- `src/data/mnist/`

## 运行实验

除特别说明外，建议在 `src/` 目录下运行实验。

```bash
python run_experiment.py --config experiment_config.yaml --experiment '{"dataset":"cifar10","model":"resnet18","defense":"fedtap","attack_mode":"lga","num_clients":100,"clients_per_round":10,"total_rounds":200}' --output_dir runs/cifar10/lga/fedtap
```

生成 CIFAR-10 rebuttal 实验命令但不实际运行：

```bash
python run_cifar10_rebuttal.py --groups root,hparam,participation --seeds 42 --rounds 200 --dry-run
```

生成可手动启动的 shell 脚本：

```bash
python run_cifar10_rebuttal.py --groups root --seeds 42 --rounds 200 --write-script scripts/run_rebuttal_root_seed42.sh
```

## 结果产物

本次归档保留轻量、可复用的结果产物，例如：

- `src/rebuttal_tables_seed42_last50.tex`
- `src/ablation_tables.tex`
- `src/alpha_sensitivity.tex`
- `src/plots_final/`
- `src/plots_alpha/`
- `src/aplots/`
- `src/ablation/*/results.json`
- `src/RFA/*/*/rfa/results.json`
- `src/exp_add/**/results.json` 以及选定的 PDF 分析图

完整训练输出、日志、checkpoint、原始数据集等重文件已通过 `.gitignore` 排除。

## 归档注意事项

当前仓库曾经跟踪过 `src/data/cifar-10-batches-py/` 和 `src/data/tiny-imagenet-200/` 下的原始数据文件。归档到 GitHub 前，建议将这些已跟踪数据文件的删除一并提交，使公开仓库只保留代码、配置、文档、轻量表格和选定图表。
