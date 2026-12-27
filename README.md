<h2 align="center">FedTAP: Temporal Trust Modeling for Robust Federated Learning</h2>

### Introduction

[联邦学习](https://proceedings.mlr.press/v54/mcmahan17a.html)允许多个参与方在保留本地数据的同时共同训练模型。每轮通信中，服务器将模型分发给部分客户端，再将它们上传的参数增量聚合为一次全局更新。服务器可以观察这些增量，却很难直接判断产生它们的数据和训练过程是否可靠。

这种信息缺口使鲁棒聚合面临两种相反的风险。一方面，在标签分布高度偏斜时，掌握稀有类别样本的客户端可能偏离多数更新。反复削弱这类更新会造成[选择偏差](https://proceedings.mlr.press/v238/bao24a.html)。另一方面，攻击者可以将扰动分散到多个通信轮次中。即使每轮的影响都受到限制，沿相近方向累积的偏差仍可能[改变训练轨迹](https://proceedings.mlr.press/v139/karimireddy21a.html)。

[部分参与](https://proceedings.mlr.press/v235/allouah24a.html)使这一矛盾更加突出。随着参与者更替，衡量偏差的群体基准也在变化。**服务器如何在保留异质客户端有效贡献的同时，限制持续偏移对未来训练的影响？**

已有工作从不同角度建立信任依据。[FLTrust](https://www.ndss-symposium.org/ndss-paper/fltrust-byzantine-robust-federated-learning-via-trust-bootstrapping/) 用服务器端干净数据校准当前更新，[FoolsGold](https://www.usenix.org/conference/raid2020/presentation/fung) 则利用客户端历史更新之间的相似性识别协同行为。FedTAP 从两类历史的时间尺度出发。全局模型每轮都在演化，单个客户端的行为证据却只在它参与时增加。我们用前者判断一条更新偏向何处，用后者决定应当保留多少偏移，并让本轮的决定影响下一轮的判断基准。

### Contributions

FedTAP（Federated Trust-aware Adaptive Propagation and Aggregation）在服务器端维护一个共享方向和每个客户端的信任度。

- **跨轮比较基准。** 从历次聚合结果中跟踪全局优化方向，使不同参与集合下的偏差估计与方向净化共享同一参照。
- **按身份累积的信任。** 将整体方向、关键坐标符号与当前任务贡献三种证据归入同一风险尺度，区分一次低可信度观测和反复出现的异常。
- **信任驱动的聚合闭环。** 将客户端信任同时用于方向净化与权重分配，结合范数裁剪约束单轮影响。最终聚合方向再参与下一轮参照的更新。

### Method

<p align="center">
  <a href="assets/fedtap-overview.png"><img src="assets/fedtap-overview.png" width="100%" alt="FedTAP 三模块闭环方法图"></a>
</p>

**图 1　FedTAP 的服务器端闭环。** 时间参考同时参与评分和投影，信任调节更新的方向与权重，聚合结果再刷新参考。[高清原图](assets/fedtap-overview.png) · [算法主流程](fedtap/aggregation/server.py)

#### 1. Temporal Reference Anchoring

记第 $t$ 轮客户端 $i$ 上传的参数增量为 $u_i$。若每轮都以当轮更新均值为基准，参与者构成的变化和模型自身的转向便会混在一起。FedTAP 用首轮平均更新的方向初始化，随后通过历轮聚合方向的指数滑动平均维护[时间参考](fedtap/aggregation/reference.py) $r_t$。

参考方向 $r_t$ 在一轮之内保持固定。服务器选取其中绝对值最大的若干坐标检验符号一致性，随后又沿同一方向投影。这样，评分时衡量的偏差与净化时衰减的分量具有共同的几何基准。

#### 2. Credibility and Trust Inference

两条夹角很小的更新，可能在少数关键坐标上符号相反。与历史方向一致的更新，也未必能降低当前模型的损失。为此，服务器保留一小组干净样本作为根集，并以根集上的损失下降方向 $g_t$ 提供任务参照。

| 偏差信号 | 比较依据 | 捕捉的变化 |
| --- | --- | --- |
| Directional | 更新与 $r_t$ 的余弦相似度 | 整体方向的偏转 |
| Sign | 显著坐标上的符号分歧率 | 全局相似度可能掩盖的局部变化 |
| Contribution | 更新与 $g_t$ 的余弦相似度 | 偏离当前任务下降方向的程度 |

[信任推断](fedtap/aggregation/trust.py)在本轮参与者中分别以中位数和中位绝对偏差校准三种信号。融合后的风险越高，**当轮可信度** $c_i$ 越低。服务器按客户端身份累积历次观测。若本次参与前的**跨轮信任度**为 $\theta_i$，且未触发迟滞，则本次参与后的信任度为

$$
\theta_i^{+} = \beta_\theta \theta_i + (1-\beta_\theta)c_i.
$$

缺席时，客户端的信任保持不变。低信任客户端重新表现正常时，迟滞机制减缓信任回升。因此，即使两位客户端本轮上传了相同的更新，它们此前的参与历史仍会影响本轮聚合。

#### 3. Purification-Based Aggregation

若一条更新同时包含沿训练方向的有效分量和偏离该方向的扰动，单独降低聚合权重会等比例削弱两者。为此，[方向净化](fedtap/aggregation/purification.py)将 $u_i$ 分解为沿 $r_t$ 的投影与正交残差。在软净化区间，信任度仅调节残差的保留比例。

$$
u_i^{\mathrm{pur}} = u_i^{\parallel} + \theta_i^{+} u_i^{\perp}.
$$

当信任度低于隔离阈值，净化步骤仅保留投影。沿参考方向的更新仍可能具有很大的范数，因此服务器依据净化后范数的中位数设定裁剪上限，再将各客户端信任度的幂归一化为聚合权重。

**跨轮反馈。** 最终聚合量 $\hat u_t$ 既更新全局模型，也决定下一轮的比较基准。令 $N$ 表示向量归一化，参考方向按下式演化。

$$
r_{t+1} = N\bigl(\beta_{\mathrm{ref}} r_t + (1-\beta_{\mathrm{ref}})N(\hat u_t)\bigr).
$$

设某个客户端在本轮之后缺席多轮。它上次的信任度保持不变，而其他客户端的更新仍会改变参考方向。当它再次参与时，服务器沿用它自己的信任记录，在新的全局参照下评估这次更新。

对于 $d$ 维模型和 $M$ 个已观察到的客户端，聚合器跨轮保留一个方向向量和每个身份的一个标量，持久状态规模为 $O(d+M)$。若本轮有 $n$ 个客户端参与，计算内积、投影与范数的总开销为 $O(nd)$，另需选取显著坐标并计算各项偏差的稳健统计量。

### Theoretical Insights

**持续偏差需要多少次观测才能改变信任？** 若某客户端连续 $m$ 次参与时的可信度均不超过 $\bar c$，展开信任递推可得

$$
\theta_i^{(m)} \leq \bar c + \beta_\theta^m \bigl(\theta_i^{(0)}-\bar c\bigr).
$$

迟滞只减缓向上恢复，因此仍满足这一上界。当初始信任高于 $\bar c$ 时，超出该水平的部分受一个几何衰减的上界约束。式中的指数记录**参与次数**。即使经过相同的通信轮次，服务器对低频客户端的判断仍可能更依赖初始信任。

**单轮偏移由什么决定？** 固定本轮已经净化、裁剪的更新，设裁剪上限为 $B_t$，恶意客户端的总聚合权重为 $W_t$。若良性客户端总权重为正，将它们的权重重新归一化得到良性子集聚合量 $\hat u_t^{(B)}$。由三角不等式可得论文附录 A.3 中的上界

$$
\lVert \hat u_t - \hat u_t^{(B)} \rVert_2 \leq 2 B_t W_t.
$$

这个乘积解释了为何净化之后仍需裁剪和加权。即便恶意更新与参考方向完全平行，裁剪仍限制其尺度。信任加权则决定它们在聚合中的相对份额，该份额还取决于同轮其他客户端的信任度。若移除恶意客户端后从头训练，参照方向与每轮的可信度都会变化，上式无法直接给出两条完整训练轨迹的距离。[递推与影响上界测试](tests/test_dynamics.py)

### Experiments

论文采用 ResNet-18，在 CIFAR-10、CIFAR-100 和 Tiny ImageNet 上研究非独立同分布数据与部分参与下的鲁棒性。[实验协议](fedtap/experiments/protocol.py)覆盖五种攻击，对照方法包括 TrimmedMean、RFA、FLTrust、FLShield、FLAME 和 FoolsGold。各方法采用相同的优化与采样设置，下文比较论文报告的多次运行均值。干净准确率（ACC）衡量正常分类能力，攻击成功率（ASR）衡量原本不属于目标类的样本在触发后被预测为目标类的比例。

#### Robustness and Model Utility

在[分布式后门攻击（DBA）](https://openreview.net/forum?id=rkgyS0VFvr)中，不同客户端分别学习触发器的局部片段。对照论文表 1 与表 2，在 CIFAR-10 上，FedTAP 与 TrimmedMean 的平均 ACC 仅相差 **0.4 个百分点**，完整触发时 FedTAP 的平均 ASR 却低 **51.8 个百分点**。仅观察正常分类能力，很难发现这一差别。

在三个数据集上，无论完整触发还是仅组合部分触发器片段，FedTAP 的平均 ASR 在所比较的方法中均为最低。这一优势在部分任务上较小。在 Tiny ImageNet 上，完整触发时 FedTAP 的平均 ASR 仅比 FLAME 低 **1.3 个百分点**。在 CIFAR-100 上，FoolsGold 的平均 ACC 更高，FedTAP 的平均 ASR 更低。

对于直接干扰模型收敛的非定向攻击，主要比较干净准确率。表 1 显示，在统计扰动攻击 ALIE 下，FedTAP 在 CIFAR-10 和 Tiny ImageNet 上的平均 ACC 最高，在 CIFAR-100 上与 FLAME 接近。在 IPM 下，FedTAP 同样在 CIFAR-10 和 Tiny ImageNet 上取得最高的平均 ACC。在 Min-Max 下，FedTAP 的优势则出现在 CIFAR-100 上。

#### Adaptive Attacks

[逐层梯度对齐攻击（LGA）](https://openaccess.thecvf.com/content/ICCV2025/papers/Yang_Stealthy_Backdoor_Attack_in_Federated_Learning_via_Adaptive_Layer-wise_Gradient_ICCV_2025_paper.pdf)参考之前的全局更新调整恶意更新，使后门目标与表面上的方向一致性并存。论文表 3 中，FedTAP 在 CIFAR-10 的这一设置下同时获得最高的平均 ACC 和最低的平均 ASR。

方向对齐时，信任推断还能否区分两类更新？论文图 3 跟踪了同一设置下两组客户端的平均信任度。训练初期，恶意客户端的平均信任度下降，良性客户端的平均信任度则逐渐稳定在较高水平。两组均值随后持续分离。这一群体差异与跨轮累积证据的设计相符，个体间是否仍有重叠则需要考察信任度的分布。

#### Ablation Studies

论文表 4 转向 CIFAR-10 上的 DBA，逐项改变七个组件，分别考察共享参考、证据来源与聚合方式。

| 干预 | 实验观察 | 对应的设计问题 |
| --- | --- | --- |
| 以当轮均值方向替代时间参考 | 完整触发 ASR 约为原来的两倍 | 保留客户端历史时，共享方向是否仍有价值 |
| 分别移除方向、符号或贡献偏差 | 去掉符号信号时 ACC 降幅最大，去掉贡献信号时 ASR 升幅最大 | 保持分类能力与抑制后门依赖哪些证据 |
| 分别取消方向净化、范数裁剪或权重锐化 | 三项消融均使 ACC 下降、ASR 上升 | 改变方向、约束尺度与分配权重能否相互替代 |

其中两项对照直接检验了闭环中的依赖关系。用当轮均值替代时间参考后，服务器仍保留客户端的信任记录，评分和投影却失去了跨轮共享的参照。取消方向净化后，服务器仍按信任度加权，低信任更新中的偏离分量却不再被单独削弱。两种变化均使完整触发 ASR 上升。

#### Sensitivity to Data Heterogeneity

论文图 4 通过改变 Dirichlet 浓度参数控制客户端标签分布的差异。随着异质性增强，FedTAP 在 ALIE 和 DBA 下的干净准确率变化相对平缓，但 DBA 的完整触发成功率上升。在各个测试浓度下，FedTAP 的完整触发 ASR 均低于 FLAME。即便正常分类能力保持稳定，标签分布的变化仍会影响后门抑制效果。

### Conclusions and Limitations

FedTAP 将跨轮历史用于两个相互关联的决策。全局轨迹提供衡量偏移的方向，客户端历史决定如何处理这种偏移。消融结果表明，在相同的信任加权机制下，对更新方向进行选择性净化仍有助于兼顾正常分类与后门抑制。不同数据集上的收益幅度相差较大，尤其在 CIFAR-100 上，即使完整触发 ASR 已是各方法中最低，平均仍有过半的非目标类样本在触发后被分到目标类。

这一设计依赖于服务器能观察单个更新、跨轮识别同一客户端，并持有具有代表性的干净根集。客户端参与稀疏时，信任调整需要更多通信轮次。根集覆盖不足或良性更新本身分成多个方向时，任务参照与时间参考都可能低估少数客户端的贡献。

参考稳定性的分析还依赖恶意参与者占少数、良性更新在共同下降方向附近集中等条件。若多个客户端长期协同操纵参考方向，单轮影响上界尚不足以保证长期稳定。后续研究可进一步考察参考方向的适应速度、不同参与频率下的信任校准，以及面向闭环本身的自适应攻击。

### Quick Start

参考环境为 Python 3.12 与 PyTorch 2.8，依赖见 [requirements.txt](requirements.txt)。[聚合器](fedtap/aggregation/)可独立接入训练循环。[联邦训练框架](fedtap/simulation/trainer.py)提供[基准任务](fedtap/benchmarks/)和实验协议，完整训练使用调用方提供的[训练日程](fedtap/experiments/schedule.py)。

### Acknowledgements

实验框架源自 [fl_aggreagtor](https://github.com/hereshecomes/fl_aggreagtor)。本项目采用 [MIT 许可](LICENSE)。
