# 系统与推理

让模型变得快速、精简和可部署的工程技术。这些脚本揭示了将研究原型转变为生产系统的优化方法。

## 脚本列表

在 Apple M 系列芯片、Python 3.12 上测量。时间为实际耗时。

| 脚本                 | 算法                                                             | 耗时   | 状态 | 视频                                               |
| -------------------- | --------------------------------------------------------------- | ------ | ---- | -------------------------------------------------- |
| `microattention.py`  | 注意力机制变体大全（MHA、GQA、MQA、滑动窗口）                        | < 1s   | 通过 | ![预览](../videos/previews/microattention.gif)      |
| `microbeam.py`       | 解码策略（贪心、top-k、top-p、束搜索、推测解码）                      | 1m 27s | 通过 | ![预览](../videos/previews/microbeam.gif)           |
| `microcheckpoint.py` | 激活/梯度检查点——用计算换内存                                       | < 1s   | 通过 | ![预览](../videos/previews/microcheckpoint.gif)     |
| `microflash.py`      | Flash Attention 算法模拟（分块、在线 softmax）                      | < 1s   | 通过 | ![预览](../videos/previews/microflash.gif)          |
| `microkv.py`         | KV 缓存（KV-Cache）机制（有缓存 vs. 无缓存、分页注意力）              | 0m 33s | 通过 | ![预览](../videos/previews/microkv.gif)             |
| `micropaged.py`      | PagedAttention（分页注意力）——vLLM 风格的分页 KV 缓存内存管理         | < 1s   | 通过 | ![预览](../videos/previews/micropaged.gif)          |
| `microparallel.py`   | 张量并行与流水线并行——分布式模型推理                                   | 0m 27s | 通过 | ![预览](../videos/previews/microparallel.gif)       |
| `microquant.py`      | 权重量化（INT8、INT4、逐通道 vs. 逐张量）                            | 1m 22s | 通过 | ![预览](../videos/previews/microquant.gif)          |
| `microrope.py`       | 旋转位置编码（RoPE）——通过旋转矩阵编码位置                            | < 1s   | 通过 | ![预览](../videos/previews/microrope.gif)           |
| `microssm.py`        | 状态空间模型（Mamba 风格）——线性时间序列建模                           | 0m 34s | 通过 | ![预览](../videos/previews/microssm.gif)            |

### 前向传播脚本

`microattention.py`、`microflash.py`、`microcheckpoint.py`、`micropaged.py` 和 `microrope.py` 是**前向传播对比**脚本——它们展示算法机制而非训练循环。这是"训练+推理"规则的有意例外：其教学价值在于并排比较不同实现。

### 算法模拟

`microflash.py` 是 Flash Attention 的**算法模拟**。纯 Python 实现会比标准注意力更慢。该脚本展示的是 Flash Attention _做了什么_（分块计算、在线 softmax），而非_为什么_它在实践中很快（GPU 内存层次结构优化）。注释中明确说明了这一区别。

## 未来候选

| 算法                              | 教学内容                                           | 备注                                                |
| --------------------------------- | ------------------------------------------------- | --------------------------------------------------- |
| **推测解码（独立版）**              | 深入探讨草稿-验证范式                                | 目前是 microbeam 的一部分；可作为独立深入讲解            |
| **连续批处理**                     | 用于吞吐量优化的动态批处理                            | vLLM 性能背后的技术                                   |
| **前缀缓存**                      | 在共享公共前缀的请求间共享 KV 缓存                     | microkv 概念的扩展                                    |
| **混合精度**                       | FP16/BF16 训练与损失缩放                             | 半精度训练的工作原理                                   |

## 学习路径

这些脚本可以按任意顺序学习，但以下顺序可以渐进式地构建概念：

```
microrope.py          → 位置如何通过旋转矩阵编码
microattention.py     → 注意力机制的实际工作原理（所有变体）
microkv.py            → 为什么 LLM 推理受内存瓶颈制约
micropaged.py         → vLLM 如何通过分页管理 KV 缓存内存
microflash.py         → 注意力如何加速（分块 + 在线 softmax）
microcheckpoint.py    → 如何通过重计算激活值训练更深的模型
microparallel.py      → 模型如何在多设备间拆分
microquant.py         → 模型如何被压缩（INT8/INT4）
microssm.py           → Mamba 模型如何完全绕过注意力机制
microbeam.py          → 解码策略如何影响输出质量
```
