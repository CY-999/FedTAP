# FedTAP: Trust-Aware Temporal Aggregation for Robust Federated Learning

在联邦学习（Federated Learning）中，后门攻击（Backdoor Attacks）和拜占庭攻击（Byzantine Attacks）可通过客户端更新干预模型训练，非独立同分布（Non-IID）的数据也会使良性更新产生差异。FedTAP 利用历史聚合方向与跨轮维护的客户端信任度，对当前更新进行净化和加权聚合。

## Methodology

**Temporal Reference.** 服务端以首轮客户端更新的均值方向初始化参考。每轮聚合后，以指数移动平均（EMA）融合既有参考与本轮归一化的聚合方向，重新归一化后用于下一轮。

**Trust Propagation.** FedTAP 比较客户端更新与参考方向的余弦偏差，以及参考方向关键坐标上的符号偏差。启用贡献项并获得验证梯度时，还计入相对服务端验证损失下降方向的余弦偏差。各项偏差经稳健标准化、加权融合并映射为当轮可信度，再按客户端以 EMA 更新信任度。

**Update Purification and Trust-Aware Aggregation.** 被隔离的更新仅保留参考方向上的投影，其余更新按信任度在原更新与投影之间插值。服务端依据净化后更新的范数中位数进行裁剪，再以信任度为基础加权聚合。启用收敛保护时，服务端在验证损失与聚合更新范数满足稳定性判据后采用更严格的筛选和聚合参数。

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

## Installation & Usage

在仓库根目录安装 Python 依赖。GPU 环境需使用与本机 CUDA 环境兼容的 PyTorch 和 torchvision。[依赖清单](requirements.txt)

```bash
python -m pip install -r requirements.txt
```

将 CIFAR-10、CIFAR-100 或 Tiny-ImageNet 解压至 `src/data/` 下的对应目录。[数据目录与下载说明](src/data/README.md)

以下 Bash 命令从仓库根目录启动 CIFAR-10 实验，采用 ResNet-18、FedTAP 聚合与 LGA 攻击设置。

```bash
cd src
python run_experiment.py --config experiment_config.yaml \
  --experiment '{"dataset":"cifar10","model":"resnet18","defense":"fedtap","attack_mode":"lga","malicious_ratio":0.2,"poison_ratio":0.2,"seed":42}' \
  --output_dir runs/cifar10/lga/fedtap
```

该设置包含 100 个客户端，每轮采样 10 个，并按 Dirichlet 分布（`α=0.5`）构造 Non-IID 客户端划分。逐轮指标写入 `src/runs/cifar10/lga/fedtap/results.json`。[多数据集对照、根集设置与结果处理](docs/experiments.md)

## Experimental Results

仓库提供 CIFAR-10、CIFAR-100 和 Tiny-ImageNet 上的对照实验结果，包含干净准确率（Clean Accuracy, ACC）和攻击成功率（Attack Success Rate, ASR）。均值与标准差按各表注明的轮次窗口汇总。

| 实验 | 结果与图表 |
| --- | --- |
| 跨数据集防御对比 | [ACC 汇总表](src/acc_all.tex)、[各数据集曲线](src/plots_final/)、[CIFAR-10 LGA 的 ACC](src/plots_final/cifar10/lga/acc_clean.pdf)与[完整触发器 ASR](src/plots_final/cifar10/lga/asr_asr_full.pdf) |
| 模块消融 | [消融结果](src/ablation/) |
| RFA 对照 | [JSON 结果](src/RFA/)、[对照表](src/rfa_fill.tex) |
| 数据异质性 | [Dirichlet α 敏感性表](src/alpha_sensitivity.tex)、[敏感性曲线](src/plots_alpha/) |

## Acknowledgements

实验框架源自 [fl_aggreagtor](https://github.com/hereshecomes/fl_aggreagtor)。
