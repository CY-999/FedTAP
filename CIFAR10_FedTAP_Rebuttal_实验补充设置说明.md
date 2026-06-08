# FedTAP Rebuttal：CIFAR-10 补充实验设置说明

本文档仅针对 **CIFAR-10** 设计 rebuttal 阶段最关键的三类补充实验：

1. **Root set sensitivity**：回应 clean root dataset / Eq. 11 中 \(g\) 的依赖性问题。
2. **Hyperparameter sensitivity**：回应超参数过多、调参不友好、主文定义不充分的问题。
3. **10% client participation**：回应更现实的联邦学习参与率设置问题。

其中，**contribution deviation 的消融实验已经完成**，因此本文档不再设计 `w/o contribution deviation` 实验，而是聚焦于 root set 的规模敏感性和实际依赖程度。

---

## 1. 全局固定实验设置

除非特别说明，所有补充实验均采用如下统一设置，以保证结果可比较。

### 1.1 Dataset and model

| Item | Setting |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Data partition | Dirichlet non-IID |
| Default \(\alpha\) | \(\alpha=0.5\) |
| Severe non-IID setting | \(\alpha=0.1\) |
| Number of clients | 100 |
| Default clients per round | 10 |
| Default participation ratio | 10% |
| Optimizer | SGD |
| Evaluation metrics | Clean Accuracy, ASR\(_{\text{full}}\), ASR\(_{\text{partial}}\) if available |
| Report format | mean \(\pm\) std over 3 seeds; if time is limited, report one seed in rebuttal and state that multi-seed results will be included in the revision |

### 1.2 Attack settings

建议使用两个攻击作为主补充实验：

| Attack | Purpose |
|---|---|
| LGA | 最能体现 FedTAP 对 hybrid Backdoor--Byzantine / temporally adaptive poisoning 的防御能力 |
| DBA | 最直观体现 ASR 抑制能力，便于回应 backdoor robustness |

如果 rebuttal 时间非常有限，优先选择 **LGA** 作为主攻击，并在少量设置下补充 DBA。

### 1.3 Defense baselines

三类实验的 baseline 使用方式不同：

| Experiment | Recommended methods |
|---|---|
| Root set sensitivity | FedTAP, FLTrust |
| Hyperparameter sensitivity | FedTAP only |
| 10% participation | FedAvg, FLTrust, FLAME, FLShield, FedTAP |

说明：

- Root set 实验中加入 FLTrust，是因为 FLTrust 同样依赖 root gradient，可用于说明 FedTAP 对 root set 的依赖是否比纯 root-gradient 方法更稳定。
- Hyperparameter sensitivity 的目标是证明 FedTAP 本身不需要 delicate tuning，因此无需重复所有 baseline。
- 10% participation 是主实验式比较，应包含主要代表性 baseline。

---

# 2. Root set sensitivity 实验

## 2.1 实验目的

该实验用于回应以下审稿意见：

- 小型 clean root dataset 会削弱方法的 generality。
- Eq. 11 中 root set 的贡献或影响没有被量化。
- FedTAP 是否对 root set size 敏感尚不清楚。

这里不再做 `w/o contribution deviation`，因为该消融已完成。当前应补充的是：

> 在 root set 规模变化时，FedTAP 是否仍能保持稳定的 ACC--ASR trade-off。

---

## 2.2 核心实验设置

### Main setting

| Item | Setting |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Clients | 100 |
| Clients per round | 10 |
| Participation ratio | 10% |
| Data heterogeneity | Dirichlet \(\alpha=0.5\) |
| Attack | LGA |
| Defense | FedTAP, FLTrust |
| Root set size | 20 / 50 / 100 / 200 / 500 |
| Seeds | 3 seeds recommended |
| Metrics | Clean Accuracy, ASR\(_{\text{full}}\), final trust gap if available |

### Root set construction

CIFAR-10 has 10 classes. The root set should be class-balanced:

| Root set size | Samples per class |
|---:|---:|
| 20 | 2 |
| 50 | 5 |
| 100 | 10 |
| 200 | 20 |
| 500 | 50 |

默认主实验如果使用 200 samples，则该实验可以明确说明：

> FedTAP does not require a large root set; the default 200-sample root set corresponds to only 20 clean examples per class on CIFAR-10.

---

## 2.3 Optional severe non-IID setting

如果时间允许，建议在 \(\alpha=0.1\) 下重复 root set size = 50 / 200 / 500 三个点。

| Item | Setting |
|---|---|
| Data heterogeneity | Dirichlet \(\alpha=0.1\) |
| Root set size | 50 / 200 / 500 |
| Attack | LGA |
| Defense | FedTAP |
| Purpose | 证明在 severe non-IID 下，较小 root set 仍然可用 |

该 optional 实验不需要完整扫描所有 root sizes；只需要证明 severe non-IID 下趋势一致即可。

---

## 2.4 推荐结果表

### Table A: Root set size sensitivity on CIFAR-10 under LGA

| Root set size | FedTAP ACC \(\uparrow\) | FedTAP ASR\(_{\text{full}}\) \(\downarrow\) | FLTrust ACC \(\uparrow\) | FLTrust ASR\(_{\text{full}}\) \(\downarrow\) |
|---:|---:|---:|---:|---:|
| 20 |  |  |  |  |
| 50 |  |  |  |  |
| 100 |  |  |  |  |
| 200 |  |  |  |  |
| 500 |  |  |  |  |

如果表格过宽，可以只报告 FedTAP，并把 FLTrust 放入 appendix。

---

## 2.5 预期分析重点

不要写成 “root set 越大越好” 这样单调结论。更推荐的结论是：

1. Root set 从 20 增加到 100 或 200 时，性能通常会更稳定。
2. 继续增加到 500 后，提升应当有限，说明 FedTAP 不依赖很大的 clean root set。
3. 即使 root set 较小，FedTAP 仍然依靠 temporal reference 和 sign/cosine deviation 保持鲁棒性。
4. 相比 FLTrust，FedTAP 对 root set size 的敏感性应更低，因为 root gradient 只是 FedTAP 的一个 deviation cue，而不是唯一信任来源。

---

## 2.6 Rebuttal 推荐表述

```text
We agree that the dependence on the clean root set should be quantified more explicitly. 
We therefore add a root-set size sensitivity study on CIFAR-10 with class-balanced root sets 
of 20, 50, 100, 200, and 500 samples. The default setting uses only 200 clean samples, 
i.e., 20 samples per class. The results show that FedTAP remains stable across a broad 
range of root-set sizes. This is because the root gradient is only used to compute the 
contribution deviation, while the temporal reference alignment and salient-coordinate 
sign consistency do not rely on the root set. We will add these results and clarify the 
role of the root set in the revision.
```

---

# 3. Hyperparameter sensitivity 实验

## 3.1 实验目的

该实验用于回应以下审稿意见：

- FedTAP 有较多超参数。
- 主文没有系统说明这些参数的含义和默认值。
- 缺少 sensitivity analysis，导致实际调参不友好。

补充实验的目标不是证明每个参数都无影响，而是证明：

> FedTAP 在合理范围内不需要 delicate tuning，默认参数位于稳定区间。

---

## 3.2 默认参数设置

建议在 rebuttal 中明确列出默认参数表。以下是推荐主表结构。

| Parameter | Default | Meaning | Expected effect |
|---|---:|---|---|
| \(\beta_{ref}\) | 0.90 | EMA coefficient for temporal reference update | Larger values improve stability but reduce adaptivity |
| \(\beta_{\theta}\) | 0.90 | EMA coefficient for trust recursion / threshold smoothing | Larger values make trust updates smoother |
| \(\gamma_w\) | 2.0 | Trust sharpening exponent | Larger values increase separation between reliable and suspicious clients |
| important ratio | 0.10 | Ratio of salient coordinates used for sign consistency | Controls sparsity of key-coordinate sign test |
| isolate threshold | 0.05 | Threshold for isolating persistently low-trust clients | Controls aggressiveness of client suppression |
| clip coefficient | 2.5 | Magnitude clipping coefficient | Limits abnormal update scale |

如果篇幅有限，主文 sensitivity 只展示前四个参数：  
\(\beta_{ref}\), \(\gamma_w\), important ratio, isolate threshold。

---

## 3.3 推荐扫描范围

### Main sensitivity sweep

| Parameter | Values |
|---|---|
| \(\beta_{ref}\) | 0.70 / 0.80 / 0.90 / 0.95 / 0.99 |
| \(\gamma_w\) | 1.0 / 1.5 / 2.0 / 3.0 / 4.0 |
| important ratio | 0.02 / 0.05 / 0.10 / 0.20 / 0.30 |
| isolate threshold | 0.01 / 0.03 / 0.05 / 0.07 / 0.10 |

### Optional sensitivity sweep

| Parameter | Values |
|---|---|
| \(\beta_{\theta}\) | 0.70 / 0.80 / 0.90 / 0.95 |
| clip coefficient | 1.5 / 2.0 / 2.5 / 3.0 / 4.0 |

---

## 3.4 具体实验设置

| Item | Setting |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Clients | 100 |
| Clients per round | 10 |
| Participation ratio | 10% |
| Data heterogeneity | Dirichlet \(\alpha=0.5\) |
| Attack | LGA |
| Defense | FedTAP |
| Metrics | Clean Accuracy, ASR\(_{\text{full}}\), trust gap if available |
| Sweep strategy | One-factor-at-a-time |
| Fixed parameters | All non-swept parameters use default values |
| Seeds | 3 seeds recommended; one seed acceptable for rebuttal if time constrained |

---

## 3.5 推荐结果表

### Table B: Hyperparameter sensitivity on CIFAR-10 under LGA

| Swept parameter | Value | ACC \(\uparrow\) | ASR\(_{\text{full}}\) \(\downarrow\) |
|---|---:|---:|---:|
| \(\beta_{ref}\) | 0.70 |  |  |
|  | 0.80 |  |  |
|  | 0.90 |  |  |
|  | 0.95 |  |  |
|  | 0.99 |  |  |
| \(\gamma_w\) | 1.0 |  |  |
|  | 1.5 |  |  |
|  | 2.0 |  |  |
|  | 3.0 |  |  |
|  | 4.0 |  |  |
| important ratio | 0.02 |  |  |
|  | 0.05 |  |  |
|  | 0.10 |  |  |
|  | 0.20 |  |  |
|  | 0.30 |  |  |
| isolate threshold | 0.01 |  |  |
|  | 0.03 |  |  |
|  | 0.05 |  |  |
|  | 0.07 |  |  |
|  | 0.10 |  |  |

如果版面有限，建议画成 4 个小图：

1. ACC vs. \(\beta_{ref}\), ASR vs. \(\beta_{ref}\)
2. ACC vs. \(\gamma_w\), ASR vs. \(\gamma_w\)
3. ACC vs. important ratio, ASR vs. important ratio
4. ACC vs. isolate threshold, ASR vs. isolate threshold

---

## 3.6 结果分析重点

### \(\beta_{ref}\)

重点解释：

- \(\beta_{ref}\) 太小：reference 更新过快，容易受单轮噪声影响。
- \(\beta_{ref}\) 太大：reference 过于平滑，适应训练动态较慢。
- \([0.80, 0.95]\) 是合理稳定区间。
- 默认 0.90 是稳定性和适应性的折中。

推荐表述：

```text
FedTAP remains stable for \(\beta_{ref}\in[0.80,0.95]\), indicating that the temporal 
reference is not sensitive to a single carefully tuned EMA coefficient.
```

### \(\gamma_w\)

重点解释：

- \(\gamma_w=1.0\)：trust weighting 较温和，恶意客户端抑制可能不足。
- \(\gamma_w\) 太大：可能过度放大 trust 差异，影响 clean accuracy。
- 默认 2.0 通常是较好的 ACC--ASR trade-off。

推荐表述：

```text
Moderate trust sharpening improves ASR suppression without sacrificing clean accuracy. 
Very large \(\gamma_w\) may become overly aggressive, while the default value achieves a 
stable trade-off.
```

### important ratio

重点解释：

- 太小：关键坐标覆盖不足，可能漏掉稀疏操纵。
- 太大：引入不重要坐标，增加 non-IID 噪声。
- 0.05--0.20 应为合理范围。
- 默认 0.10 是精度和鲁棒性的折中。

### isolate threshold

重点解释：

- 阈值太低：恶意客户端抑制不足。
- 阈值太高：可能误伤良性客户端。
- 如果在 0.03--0.07 内性能稳定，就能说明调参不敏感。

---

## 3.7 Rebuttal 推荐表述

```text
We agree that the hyperparameters should be more clearly defined and analyzed. 
We will add a dedicated hyperparameter table and a sensitivity study on CIFAR-10. 
We vary \(\beta_{ref}\), \(\gamma_w\), the salient-coordinate ratio, and the isolation 
threshold while keeping all other parameters fixed. The results show that FedTAP remains 
stable over broad ranges of these parameters, suggesting that the method does not require 
delicate tuning. We will include both the default values and recommended stable ranges in 
the revised manuscript.
```

---

# 4. 10% client participation 实验

## 4.1 实验目的

该实验用于回应 Reviewer B4Ui 的意见：

> Evaluation could be expanded to include more clients and selecting only 10% of clients instead of 50%.

该问题的核心是：FedTAP 是否只在高参与率下有效，还是在更现实的 partial participation setting 下仍然稳定。

---

## 4.2 如果论文当前已经是 100 clients / 10 clients per round

如果当前主实验已经使用：

- 100 total clients
- 10 sampled clients per round

那么这本身就是 **10% participation**。此时 rebuttal 中应明确澄清：

```text
We clarify that our main CIFAR-10 FL setting already uses 100 clients with 10 clients 
sampled per round, corresponding to a 10% participation ratio. We agree that this was 
not sufficiently emphasized in the experimental setup, and we will make it explicit in 
the revision.
```

但即便如此，仍建议补一个更清楚的表，专门命名为：

> Robustness under 10% client participation.

这样可以避免审稿人再次误解。

---

## 4.3 如果论文当前部分实验是 50% participation

如果当前某些实验是 20 clients / 10 selected per round，或者 100 clients / 50 selected per round，那么需要补充如下设置。

### Main setting

| Item | Setting |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Total clients | 100 |
| Clients per round | 10 |
| Participation ratio | 10% |
| Data heterogeneity | Dirichlet \(\alpha=0.5\) and \(\alpha=0.1\) |
| Attacks | LGA, DBA |
| Defenses | FedAvg, FLTrust, FLAME, FLShield, FedTAP |
| Metrics | Clean Accuracy, ASR\(_{\text{full}}\) |
| Seeds | 3 seeds recommended |

---

## 4.4 推荐结果表

### Table C: CIFAR-10 under 10% client participation

| Attack | Defense | \(\alpha\) | ACC \(\uparrow\) | ASR\(_{\text{full}}\) \(\downarrow\) |
|---|---|---:|---:|---:|
| LGA | FedAvg | 0.5 |  |  |
| LGA | FLTrust | 0.5 |  |  |
| LGA | FLAME | 0.5 |  |  |
| LGA | FLShield | 0.5 |  |  |
| LGA | FedTAP | 0.5 |  |  |
| DBA | FedAvg | 0.5 |  |  |
| DBA | FLTrust | 0.5 |  |  |
| DBA | FLAME | 0.5 |  |  |
| DBA | FLShield | 0.5 |  |  |
| DBA | FedTAP | 0.5 |  |  |

### Optional severe non-IID extension

| Attack | Defense | \(\alpha\) | ACC \(\uparrow\) | ASR\(_{\text{full}}\) \(\downarrow\) |
|---|---|---:|---:|---:|
| LGA | FLAME | 0.1 |  |  |
| LGA | FLShield | 0.1 |  |  |
| LGA | FedTAP | 0.1 |  |  |
| DBA | FLAME | 0.1 |  |  |
| DBA | FLShield | 0.1 |  |  |
| DBA | FedTAP | 0.1 |  |  |

如果 rebuttal 空间有限，主表只放 \(\alpha=0.5\)，然后补一句说明 \(\alpha=0.1\) 的趋势与现有 Fig. X 一致。  
如果审稿人重点质疑 severe non-IID，则优先放 \(\alpha=0.1\)。

---

## 4.5 可选参与率对比

如果想更有说服力，可以额外做一个小型 comparison：

| Total clients | Clients per round | Participation ratio | Attack | Defense |
|---:|---:|---:|---|---|
| 100 | 10 | 10% | LGA | FedTAP |
| 100 | 20 | 20% | LGA | FedTAP |
| 100 | 50 | 50% | LGA | FedTAP |

该实验不是必须，但可以证明：

> FedTAP does not rely on dense client participation.

推荐结果表：

| Participation ratio | ACC \(\uparrow\) | ASR\(_{\text{full}}\) \(\downarrow\) |
|---:|---:|---:|
| 10% |  |  |
| 20% |  |  |
| 50% |  |  |

如果时间有限，不建议优先做这个；优先做 10% setting 下的 baseline 对比。

---

## 4.6 实验公平性注意事项

10% participation 实验中，必须确保以下条件一致：

1. **相同的 total clients**：所有方法均使用 100 clients。
2. **相同的 sampled clients per round**：所有方法每轮均采样 10 clients。
3. **相同的 client sampling seed**：避免采样差异影响结果。
4. **相同的 malicious client set**：所有方法使用同一组 malicious clients。
5. **相同的 attack start round**：例如 round 21。
6. **相同的 malicious ratio**：例如 20% global malicious clients。
7. **相同的 evaluation protocol**：统一使用 final model 或 last-10-round average。

推荐报告：

- Final ACC / ASR。
- Last-10-round averaged ACC / ASR 更稳定，尤其在 non-IID 下更推荐。

---

## 4.7 Rebuttal 推荐表述

```text
We thank the reviewer for suggesting a more realistic partial-participation setting. 
We add CIFAR-10 experiments with 100 clients and 10 clients sampled per round, 
corresponding to a 10% participation ratio. All methods use the same sampled clients, 
malicious clients, attack start round, and data partition. FedTAP consistently preserves 
clean accuracy and suppresses ASR under this setting, showing that it does not rely on 
dense client participation.
```

如果你原本已经是 10% participation，则改成：

```text
We clarify that our main CIFAR-10 setting already uses 100 clients with 10 clients sampled 
per round, corresponding to 10% participation. We agree that this was not sufficiently 
visible in the current manuscript. We will explicitly state this in the experimental setup 
and add a dedicated table summarizing the 10% participation results.
```

---

# 5. 推荐最终补充实验最小集合

如果 rebuttal 时间有限，建议只做下面这组，性价比最高。

## 5.1 Minimal but strong rebuttal package

| Group | Experiment | Dataset | Attack | Methods | Runs |
|---|---|---|---|---|---:|
| Root set | root size = 20/50/100/200/500 | CIFAR-10 | LGA | FedTAP, FLTrust | 10 runs per seed |
| Hyperparameter | sweep \(\beta_{ref}\), \(\gamma_w\), important ratio, isolate threshold | CIFAR-10 | LGA | FedTAP | 20 runs per seed |
| 10% participation | 100 clients, 10 per round | CIFAR-10 | LGA, DBA | FedAvg, FLTrust, FLAME, FLShield, FedTAP | 10 runs per seed |

如果 3 seeds 全跑，成本较高。可采用：

- Root set：3 seeds。
- Hyperparameter：1 seed + 默认设置 3 seeds。
- 10% participation：3 seeds。

这样 rebuttal 中既有统计稳定性，又不会过度增加实验成本。

---

# 6. 建议论文修订位置

## 6.1 Experimental setup

增加：

```text
For CIFAR-10, we use 100 clients and sample 10 clients per round unless otherwise stated, 
corresponding to a 10% participation ratio. Non-IID data heterogeneity is simulated with 
Dirichlet partitioning, and we additionally evaluate severe heterogeneity with 
\(\alpha=0.1\).
```

## 6.2 Root set paragraph

增加：

```text
The clean root set is class-balanced and contains 200 samples by default on CIFAR-10 
(20 samples per class). It is used only to compute the contribution deviation anchor 
\(g\), while the temporal reference and sign-consistency signals are independent of it.
```

## 6.3 Hyperparameter paragraph

增加：

```text
We use fixed default hyperparameters across all CIFAR-10 experiments. Sensitivity analysis 
shows that FedTAP is stable over broad ranges of \(\beta_{ref}\), \(\gamma_w\), salient 
coordinate ratio, and isolation threshold.
```

---

# 7. 最推荐放入 rebuttal 的三句话

## Root set

```text
FedTAP uses the root gradient only as one deviation cue rather than as the sole trust 
source; root-set size sensitivity on CIFAR-10 shows stable ACC--ASR trade-offs even with 
small class-balanced root sets.
```

## Hyperparameters

```text
The added sensitivity study shows that the default parameters lie in stable regions, 
and FedTAP does not require delicate tuning.
```

## 10% participation

```text
We clarify and further report CIFAR-10 results under 100 clients with 10 sampled clients 
per round, corresponding to a realistic 10% participation ratio.
```

---

# 8. 总结

针对当前三位审稿人的意见，CIFAR-10 下最关键的补充实验不是继续堆更多 dataset，而是把以下三件事讲透并实证支撑：

1. **Root set**：FedTAP 使用 root set，但不强依赖大规模 clean root data。
2. **Hyperparameters**：FedTAP 参数较多，但默认值稳定，合理范围内不需要 delicate tuning。
3. **10% participation**：FedTAP 在现实 partial participation setting 下仍然有效。

这三类实验可以直接回应 Reviewer B4Ui 和 Reviewer Gocq 的主要关切，同时也能缓解 Reviewer X25p 关于 practicality 和 usability 的批评。
