# Experimental Protocols

本页命令以 `src/` 为工作目录，使用 Bash 执行。数据布局和基础参数分别见[数据准备](../src/data/README.md)与[`experiment_config.yaml`](../src/experiment_config.yaml)。

## Cross-Dataset Evaluation

以下实验在 CIFAR-10、CIFAR-100 和 Tiny-ImageNet 上以 ResNet-18 为骨干模型，在多轮 DBA（`a_m`）设置下对比 FedTAP 与 FedAvg。每个数据集和防御方法组合分别生成 `results.json`。`lga` 对应 LGA。拜占庭攻击对照可将 `attack_mode` 设为 `alie`、`pure_ipm`、`pure_minmax` 或 `untargeted_label_flip`，并沿用相同的客户端划分和采样设置。

```bash
for dataset in cifar10 cifar100 tinyimagenet; do
  for defense in fedtap fedavg; do
    python run_experiment.py --config experiment_config.yaml \
      --experiment "{\"dataset\":\"$dataset\",\"model\":\"resnet18\",\"defense\":\"$defense\",\"attack_mode\":\"a_m\",\"malicious_ratio\":0.2,\"poison_ratio\":0.2,\"seed\":42}" \
      --output_dir "runs/$dataset/a_m/$defense"
  done
done
```

`--experiment` 接收 JSON 字符串，可指定 `seed`、`clients_per_round`、`total_rounds` 和 `start_round`。客户端总数与 Non-IID 划分的 Dirichlet α 分别由 YAML 中的 `federated_learning.num_clients` 和 `federated_learning.data_distribution.non_iid_alpha` 设定。当 `defenses.FedTAP.profile` 为 `auto` 时，入口按配置中的攻击类别选用 `base` 或 `strict` 参数组。FedTAP 的其他运行参数可通过 JSON 中的 `defense_config` 覆盖。

## CIFAR-10 Root Set and Client Participation

在 CIFAR-10 上使用 ResNet-18，从 100 个客户端中每轮采样 10 个（参与率 10%）。可在 Dirichlet `α=0.5` 或 `α=0.1` 的 Non-IID 划分下比较干净准确率与完整触发器 ASR。各对照组共享随机种子、数据划分、攻击起始轮次和评估窗口。

根集规模对照可在 LGA 设置下比较 FedTAP 与 FLTrust。实验入口从 CIFAR-10 测试数据中按类别构造服务端验证子集，默认每类 20 个样本。为每种根集规模使用独立的 YAML 配置，在 `raia_defense` 下添加 `validation_set_size.cifar10`，并以 `--config` 指定对应文件。根集总规模可设为 20、50、100、200、500，分别对应每类 2、5、10、20、50 个样本。

参数敏感性分析可逐一调整 `beta_ref`（参考方向的 EMA 系数）、`gamma_w`（信任权重指数）、`important_ratio`（参与符号比较的坐标比例）或 `isolate_th`（隔离阈值），其余条件保持一致。分别报告跨随机种子的统计量与单次运行末段的跨轮统计量。

## Result Processing

绘图与制表均读取 `runs/<dataset>/<attack>/<defense>/results.json`。以下命令使用 CIFAR-10 的 DBA 实验输出，以原始逐轮指标绘制曲线，并汇总最后 50 轮的均值和标准差。[绘图脚本](../src/draft/plt.py)、[制表脚本](../src/process_data.py)

```bash
python draft/plt.py --runs_dir runs --dataset cifar10 --attack a_m --out_dir plots --asr_key asr_full
python process_data.py --runs_dir runs --dataset cifar10 --attack a_m --last_k 50 --out_tex runs/cifar10/a_m/summary.tex
```

可用 `--end_round` 为绘图与制表设定相同的截止轮次。PDF 曲线写入 `plots/cifar10/a_m/`。
