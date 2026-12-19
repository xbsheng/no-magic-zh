# 上游新增算法导读

本地中文版固定在 [a3e4793](https://github.com/no-magic-ai/no-magic/tree/a3e4793358d8645d0dead035003c7997e51d6f6d)，有 30 个脚本。核对 [2026-10-15 的上游提交 54d5c41](https://github.com/no-magic-ai/no-magic/tree/54d5c4138041c46fd45883d2add6458f1e6a9cf9) 时，上游目录共有 54 个示例。下表列出 24 个新增文件，入口指向英文上游脚本。上游也可能修改已有脚本，详情见[版本差异](https://github.com/no-magic-ai/no-magic/compare/a3e4793358d8645d0dead035003c7997e51d6f6d...54d5c4138041c46fd45883d2add6458f1e6a9cf9)。

练习时先确定脚本的验证方式。训练和推理的示例需要检查学习结果，纯算法演示可以用有确定答案的小输入检验，比较实验要关注数据、预算和指标是否一致。[上游示例目录](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/docs/catalog.json)

## 基础算法

| 上游脚本 | 阅读重点 |
| --- | --- |
| [attention_vs_none.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/01-foundations/attention_vs_none.py) | 固定任务并比较有无注意力，检查模型是否能利用较远的输入。 |
| [microerrorbars.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/01-foundations/microerrorbars.py) | 在真值已知的模拟中检查区间覆盖率，再比较配对评测和独立评测的误差。 |
| [microlstm.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/01-foundations/microlstm.py) | 跟踪输入、遗忘、输出与候选状态，观察门控怎样保留长期信息。 |
| [microresnet.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/01-foundations/microresnet.py) | 在有无残差连接的网络中对照梯度传播与训练结果。 |
| [microvit.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/01-foundations/microvit.py) | 将小图像切成块并转成 token，跟踪位置表示、注意力与分类输出。 |
| [rnn_vs_gru_vs_lstm.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/01-foundations/rnn_vs_gru_vs_lstm.py) | 在同一序列任务上比较三种循环模型对远距离依赖的保留。 |

## 对齐与训练技术

| 上游脚本 | 阅读重点 |
| --- | --- |
| [adam_vs_sgd.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/02-alignment/adam_vs_sgd.py) | 观察参数自适应步长对收敛的影响，比较时保持目标与起点相同。 |
| [microdistill.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/02-alignment/microdistill.py) | 让小模型拟合教师输出，比较软标签与只用硬标签的训练信号。 |
| [microrome.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/02-alignment/microrome.py) | 用秩一更新修改一项模型关联，并检查邻近输入是否发生意外变化。 |
| [microsft.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/02-alignment/microsft.py) | 把原始文本预训练与指令数据微调接起来，观察数据变化如何改变输出。 |

## 系统与推理优化

| 上游脚本 | 阅读重点 |
| --- | --- |
| [microbm25.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/03-systems/microbm25.py) | 比较词频、TF-IDF 和 BM25，观察词频饱和与文档长度怎样影响排序。 |
| [microcomplexssm.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/03-systems/microcomplexssm.py) | 对照复数状态与成对实数状态，观察同一递推的两种表达。 |
| [microcot.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/03-systems/microcot.py) | 重复采样微型模型的推理轨迹，检查答案投票的效果与轨迹可解释性的差别。 |
| [microdiscretize.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/03-systems/microdiscretize.py) | 对同一连续动态使用不同离散化方案，比较稳定性与时间步长。 |
| [microroofline.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/03-systems/microroofline.py) | 分别估计算术量和内存流量，再用测时判断吞吐受哪一项限制。 |
| [microspeculative.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/03-systems/microspeculative.py) | 跟踪草稿模型提出 token、目标模型核验候选的流程，检查接受率。 |
| [microturboquant.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/03-systems/microturboquant.py) | 比较旋转前后的坐标分布，观察向量量化误差如何变化。 |
| [microvectorsearch.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/03-systems/microvectorsearch.py) | 用精确近邻作参照，比较近似搜索的召回与计算量。 |
| [microwatermark.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/03-systems/microwatermark.py) | 观察示例生成文本与统计检测结果的对应关系。 |

## Agent 算法

| 上游脚本 | 阅读重点 |
| --- | --- |
| [microbandit.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/04-agents/microbandit.py) | 比较 ε-贪心、UCB 和 Thompson 采样的探索成本及累积遗憾。 |
| [micromcts.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/04-agents/micromcts.py) | 按选择、扩展、模拟与回传追踪树搜索。 |
| [micromemory.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/04-agents/micromemory.py) | 查看控制器如何通过读写改变外部记忆状态。 |
| [microminimax.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/04-agents/microminimax.py) | 在双人零和游戏中追踪极大极小搜索，并对照 α–β 剪枝减少的节点。 |
| [microreact.py](https://github.com/no-magic-ai/no-magic/blob/54d5c4138041c46fd45883d2add6458f1e6a9cf9/04-agents/microreact.py) | 在内置教学环境中跟踪推理、行动与观察循环。 |
