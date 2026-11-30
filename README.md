# FedTAP: Trust-Aware Temporal Aggregation for Robust Federated Learning

## Overview

联邦学习（Federated Learning）依赖服务端聚合各客户端的模型更新。后门攻击（Backdoor Attacks）和拜占庭攻击（Byzantine Attacks）均可通过客户端更新干预训练。在非独立同分布（Non-IID）的数据条件下，良性客户端的更新也可能存在差异，使单轮判断更加困难。FedTAP 在鲁棒聚合（Robust Aggregation）中利用跨轮信息。服务端以历史聚合方向衡量当前更新的一致性，并逐轮维护各客户端的信任度，据此调节更新净化和聚合权重。

仓库提供 FedTAP 和多种聚合基线，并在 CIFAR-10、CIFAR-100 与 Tiny-ImageNet 上采用统一的实验入口组织对照评估。

## Methodology

### Temporal Reference

服务端以首轮客户端更新的均值方向初始化时序参考。每轮聚合完成后，服务端以指数移动平均（EMA）融合上一参考方向与本轮归一化的聚合方向，随后重新归一化，作为下一轮的一致性参照。

### Credibility and Trust Propagation

FedTAP 计算客户端更新相对于参考方向的余弦偏差，以及参考方向绝对值较大的坐标上的符号偏差。启用贡献项并获得服务端验证梯度时，还计算客户端更新相对于验证损失下降方向的余弦偏差。各项偏差经稳健标准化和加权融合后，映射为当轮可信度。服务端按客户端标识对可信度进行 EMA，并限制低信任状态下的回升幅度。

### Update Purification and Trust-Aware Aggregation

当客户端信任度低于隔离阈值时，净化仅保留该更新在参考方向上的投影。未被隔离的更新按信任度在原更新与投影之间插值。服务端根据净化后更新的范数中位数进行裁剪，再以信任度的幂为基础构造归一化权重并加权聚合。启用收敛保护时，服务端跟踪验证损失与聚合更新范数的 EMA 相对变化，在满足稳定性判据后启用更严格的筛选与聚合参数。

主实验入口通过防御工厂加载 [`__FedTAP.py`](src/defenses/__FedTAP.py)。[`FedTAP.py`](src/defenses/FedTAP.py) 提供 `no_temporal_ref` 消融选项，以当轮客户端更新的均值方向替代跨轮参考。

## Repository Structure

```text
docs/                   实验协议、参数与结果处理
src/
  attacks/              联邦学习攻击实现
  data/                 数据加载、客户端划分与服务端验证集
  defenses/             FedTAP 与 FedAvg、FLTrust、FLAME、RFA 等聚合基线
  evaluation/           准确率、ASR 等评估指标
  models/               ResNet、ViT 与 CNN
  utils/                日志、checkpoint 和 BN 校准
  run_experiment.py     主实验入口
  experiment_config.yaml 基础实验配置
  process_data.py       指标汇总与 LaTeX 表格导出
  draft/plt.py          ACC 与 ASR 曲线
```

## Installation

在仓库根目录安装 Python 依赖。GPU 环境需使用与本机 CUDA 环境兼容的 PyTorch 和 torchvision。[依赖清单](requirements.txt)

```bash
python -m pip install -r requirements.txt
```

## Dataset Preparation

将 CIFAR-10、CIFAR-100 或 Tiny-ImageNet 解压至 `src/data/` 下的对应目录。[数据目录与下载说明](src/data/README.md)

## Quick Start

以下 Bash 命令从仓库根目录启动 CIFAR-10 实验，采用 ResNet-18、FedTAP 聚合与 LGA 攻击设置。

```bash
cd src
python run_experiment.py --config experiment_config.yaml \
  --experiment '{"dataset":"cifar10","model":"resnet18","defense":"fedtap","attack_mode":"lga","malicious_ratio":0.2,"poison_ratio":0.2,"seed":42}' \
  --output_dir runs/cifar10/lga/fedtap
```

该设置包含 100 个客户端，每轮采样 10 个，并按 Dirichlet 分布（`α=0.5`）构造 Non-IID 客户端划分。逐轮指标写入 `src/runs/cifar10/lga/fedtap/results.json`。[多数据集对照、根集设置与结果处理](docs/experiments.md)

## Experimental Results

评估指标包括干净准确率（Clean Accuracy, ACC）和攻击成功率（Attack Success Rate, ASR）。ASR 对应具体的触发器与评估设置，表中的均值和标准差按各表注明的轮次窗口汇总。

| 实验 | 结果与图表 |
| --- | --- |
| 跨数据集防御对比 | [ACC 汇总表](src/acc_all.tex)、[各数据集曲线](src/plots_final/)、[CIFAR-10 LGA 的 ACC](src/plots_final/cifar10/lga/acc_clean.pdf)与[完整触发器 ASR](src/plots_final/cifar10/lga/asr_asr_full.pdf) |
| 模块消融 | [消融结果](src/ablation/) |
| RFA 对照 | [JSON 结果](src/RFA/)、[对照表](src/rfa_fill.tex) |
| 数据异质性 | [Dirichlet α 敏感性表](src/alpha_sensitivity.tex)、[敏感性曲线](src/plots_alpha/) |

## Acknowledgements

实验框架源自 [fl_aggreagtor](https://github.com/hereshecomes/fl_aggreagtor)。
