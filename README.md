# FedTAP · 面向鲁棒联邦学习的信任感知时序聚合

FedTAP 是一种面向后门攻击和 Byzantine 攻击的联邦学习服务端聚合方法。它将历史聚合方向和客户端跨轮信任状态引入当前轮决策，根据更新与参考方向的一致性调整客户端权重，并以投影净化降低低信任更新的影响。仓库提供 FedTAP、防御基线和联邦学习实验框架，支持在 CIFAR-10、CIFAR-100 和 Tiny-ImageNet 上比较干净准确率与攻击成功率。

## 方法

1. **时序参考方向**。首轮用客户端更新的均值初始化参考方向，后续以归一化聚合更新的指数移动平均（EMA）维护参考。
2. **可信度与跨轮信任**。根据余弦偏差、参考方向关键坐标上的符号差异对客户端更新评分。启用贡献项且提供干净验证集时，评分同时考虑更新与验证损失下降方向的偏差。按客户端标识对逐轮可信度做 EMA，得到跨轮信任。
3. **投影净化与加权聚合**。低信任更新沿参考方向投影，其余更新按信任度混合原始更新和投影。净化后进行范数裁剪，并按信任度生成归一化聚合权重。
4. **收敛监测**。启用收敛保护时，服务端监测验证损失和聚合更新范数的 EMA 相对变化。检测到稳定阶段后，使用更严格的筛选和聚合参数。

主实验入口通过防御工厂加载 [__FedTAP.py](src/defenses/__FedTAP.py)。另一个实现 [FedTAP.py](src/defenses/FedTAP.py) 提供关闭跨轮参考 EMA 的 `no_temporal_ref` 消融选项。

## 目录结构

```text
docs/                   实验参数、复现设置与绘图命令
src/
  attacks/              联邦学习攻击实现
  data/                 数据加载、联邦划分与服务端验证集
  defenses/             FedTAP 与 FedAvg、FLTrust、FLAME、RFA 等防御基线
  evaluation/           准确率、ASR 等评估指标
  models/               ResNet、ViT 与 CNN
  utils/                日志、checkpoint 和 BN 校准
  run_experiment.py     主实验入口
  experiment_config.yaml
  process_data.py       指标汇总与 LaTeX 表格导出
  draft/plt.py          ACC 与 ASR 曲线
```

## 环境与运行

在仓库根目录的 Python 环境中安装 [依赖](requirements.txt)。使用 GPU 时，选择与本机 CUDA 环境匹配的 PyTorch 和 torchvision。

```bash
python -m pip install -r requirements.txt
```

按[数据准备说明](src/data/README.md)将相应数据集放入 `src/data/`。以下 Bash 命令从仓库根目录开始，运行 CIFAR-10 上的 FedTAP 防御实验，攻击设置为 LGA。

```bash
cd src
python run_experiment.py --config experiment_config.yaml \
  --experiment '{"dataset":"cifar10","model":"resnet18","defense":"fedtap","attack_mode":"lga","malicious_ratio":0.2,"poison_ratio":0.2,"seed":42}' \
  --output_dir runs/cifar10/lga/fedtap
```

该命令使用配置文件中的 100 个客户端、每轮 10 个客户端和 Dirichlet `α=0.5`，指标写入 `src/runs/cifar10/lga/fedtap/results.json`。跨数据集命令、服务端根集配置和结果处理见[实验指南](docs/experiments.md)。

## 实验结果

| 实验 | 结果与图表 |
| --- | --- |
| 跨数据集防御对比 | [ACC 汇总表](src/acc_all.tex)、[CIFAR-10 LGA 准确率](src/plots_final/cifar10/lga/acc_clean.pdf)、[CIFAR-10 LGA 完整触发器 ASR](src/plots_final/cifar10/lga/asr_asr_full.pdf)、[各数据集曲线](src/plots_final/) |
| 模块消融 | [消融结果](src/ablation/) |
| RFA 对照 | [JSON 结果](src/RFA/)、[对照表](src/rfa_fill.tex) |
| 数据异质性 | [Dirichlet α 敏感性表](src/alpha_sensitivity.tex)、[敏感性曲线](src/plots_alpha/) |

ACC 表示无触发器测试样本上的分类准确率，ASR 表示相应触发器设置下攻击达到目标的比例。汇总表中的跨轮均值和标准差以表注标明的统计窗口为准。

## 论文

吉林大学 NODI Lab. 的研究稿件介绍了 FedTAP 的方法设计。[FedTAP: Trust-Aware Temporal Aggregation for Robust Federated Learning](FedTAP.pdf)

## 致谢

实验框架源自 [fl_aggreagtor](https://github.com/hereshecomes/fl_aggreagtor)。
