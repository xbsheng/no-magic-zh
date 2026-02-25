# 对齐与训练技术

用于引导、微调（Fine-tuning）和对齐预训练后模型的方法。这些技术将基础模型转变为可用的工具。

## 脚本列表

在 Apple M 系列芯片、Python 3.12 上测量。时间为实际耗时。

| 脚本                | 算法                                                                       | 耗时   | 状态 | 视频                                              |
| ------------------- | -------------------------------------------------------------------------- | ------ | ---- | ------------------------------------------------- |
| `microbatchnorm.py` | 批归一化（Batch Normalization）——内部协变量偏移与运行统计量                      | 0m 34s | 通过 | ![预览](../videos/previews/microbatchnorm.gif)     |
| `microdpo.py`       | 直接偏好优化（DPO）                                                          | 2m 42s | 通过 | ![预览](../videos/previews/microdpo.gif)           |
| `microdropout.py`   | Dropout（随机失活）、权重衰减与早停作为正则化（Regularization）手段              | 3m 21s | 通过 | ![预览](../videos/previews/microdropout.gif)       |
| `microgrpo.py`      | 组相对策略优化（GRPO）（DeepSeek 对 RLHF 的简化）                              | 0m 23s | 通过 | ![预览](../videos/previews/microgrpo.gif)          |
| `microlora.py`      | 低秩适配（LoRA）微调                                                         | 2m 32s | 通过 | ![预览](../videos/previews/microlora.gif)          |
| `micromoe.py`       | 混合专家（MoE）与稀疏路由（混合自动微分）                                       | 0m 06s | 通过 | ![预览](../videos/previews/micromoe.gif)           |
| `microppo.py`       | 近端策略优化（PPO）用于 RLHF（混合自动微分）                                    | 0m 34s | 通过 | ![预览](../videos/previews/microppo.gif)           |
| `microqlora.py`     | QLoRA——用 LoRA 适配器微调 4 位量化模型                                        | 2m 27s | 通过 | ![预览](../videos/previews/microqlora.gif)         |
| `microreinforce.py` | REINFORCE——带基线的原始策略梯度                                               | 5m 39s | 通过 | ![预览](../videos/previews/microreinforce.gif)     |

### 混合自动微分脚本

`microppo.py` 和 `micromoe.py` 使用**混合自动微分方法**以满足运行时间约束：

- **microppo：** 策略模型使用标量自动微分（`Value` 类）。奖励模型和价值函数使用普通浮点数组与手动梯度——它们在 PPO 循环之前单独训练。
- **micromoe：** 路由器使用标量自动微分。专家 MLP 使用普通浮点数组——路由决策才是核心新机制，而非专家的前向传播。

详见 `docs/autograd-interface.md` 了解规范接口，以及 `docs/implementation.md` 了解各脚本的实现细节。

## 未来候选

| 算法                     | 教学内容                             | 备注                           |
| ------------------------ | ----------------------------------- | ------------------------------ |
| **学习率调度**            | 预热、余弦衰减、阶梯衰减              | 调度策略选择如何影响收敛          |
| **知识蒸馏**              | 训练小模型模仿大模型                  | 通过软目标实现压缩               |

## 学习路径

这些脚本建立在基础层之上。推荐顺序：

```
microbatchnorm.py   → 归一化激活值如何稳定训练
microdropout.py     → 正则化如何防止过拟合
microlora.py        → 高效微调如何工作（仅 1% 的参数）
microqlora.py       → 量化如何与 LoRA 结合以节省内存
microreinforce.py   → 策略梯度如何将奖励转化为学习信号
microdpo.py         → 偏好对齐如何工作（无需奖励模型）
microppo.py         → RLHF 如何工作（完整的奖励→策略循环）
microgrpo.py        → DeepSeek 如何用组相对奖励简化 RLHF
micromoe.py         → 稀疏路由如何扩展模型容量
```
