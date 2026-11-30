# 实验配置与复现

本页命令均在 `src/` 目录下使用 Bash 执行。数据布局见[数据准备](../src/data/README.md)，基础参数见 [experiment_config.yaml](../src/experiment_config.yaml)。

## 多数据集对照

以下命令在 CIFAR-10、CIFAR-100 和 Tiny-ImageNet 上使用 ResNet-18，对比 FedTAP 和 FedAvg。每个组合输出一个独立的 `results.json`。`a_m` 对应多轮 DBA，`lga` 对应 LGA，Byzantine 对照可将 `attack_mode` 设为 `alie`、`pure_ipm`、`pure_minmax` 或 `untargeted_label_flip`，并沿用相同的客户端划分和采样设置。

```bash
for dataset in cifar10 cifar100 tinyimagenet; do
  for defense in fedtap fedavg; do
    python run_experiment.py --config experiment_config.yaml \
      --experiment "{\"dataset\":\"$dataset\",\"model\":\"resnet18\",\"defense\":\"$defense\",\"attack_mode\":\"a_m\",\"malicious_ratio\":0.2,\"poison_ratio\":0.2,\"seed\":42}" \
      --output_dir "runs/$dataset/a_m/$defense"
  done
done
```

`--experiment` 接收 JSON 字符串。`seed`、`clients_per_round`、`total_rounds` 和 `start_round` 可在此指定。客户端总数和非 IID 划分的 Dirichlet α 分别由 YAML 的 `federated_learning.num_clients` 和 `federated_learning.data_distribution.non_iid_alpha` 控制。`defenses.FedTAP.profile` 为 `auto` 时，入口按配置中的攻击类别选择 `base` 或 `strict` 参数档。FedTAP 的其他运行参数可通过 JSON 中的 `defense_config` 覆盖。

## CIFAR-10 服务端根集与参与率

在 CIFAR-10 上可使用 ResNet-18、100 个客户端、每轮采样 10 个客户端（10% 参与率），在 Dirichlet `α=0.5` 或 `α=0.1` 的非 IID 设置下比较准确率和完整触发器 ASR。对照各组采用相同的随机种子、数据划分、攻击开始轮和评估窗口。

根集规模对照可采用 LGA，并比较 FedTAP 与 FLTrust。入口从 CIFAR-10 测试数据中按类构造服务端验证子集，默认每类 20 个样本。扫描时为每个规模单独复制 YAML 配置，在现有 `raia_defense` 下添加 `validation_set_size.cifar10`，再用 `--config` 选择对应文件。总规模可设为 20、50、100、200、500，分别对应每类 2、5、10、20、50 个样本。

FedTAP 参数敏感性实验可在固定其余条件时分别改变 `beta_ref`（参考方向 EMA）、`gamma_w`（信任权重指数）、`important_ratio`（符号比较的坐标比例）或 `isolate_th`（隔离阈值）。跨种子统计和同一条曲线末段的跨轮统计应分别记录。

## 曲线与表格

[绘图脚本](../src/draft/plt.py)和[汇总脚本](../src/process_data.py)读取 `runs/<dataset>/<attack>/<defense>/results.json`。以下命令使用上面的 CIFAR-10 DBA 输出，绘图默认使用原始曲线，表格汇总最后 50 轮的均值和标准差。

```bash
python draft/plt.py --runs_dir runs --dataset cifar10 --attack a_m --out_dir plots --asr_key asr_full
python process_data.py --runs_dir runs --dataset cifar10 --attack a_m --last_k 50 --out_tex runs/cifar10/a_m/summary.tex
```

可用 `--end_round` 在绘图和制表中统一截断轮次。绘图脚本在 `plots/cifar10/a_m/` 生成 PDF 曲线。
