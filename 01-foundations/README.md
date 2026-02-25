# 基础算法

构成现代 AI 系统基石的核心算法。这些是最基本的原语——理解了它们，其余一切都是组合。

## 脚本列表

在 Apple M 系列芯片、Python 3.12 上测量。时间为实际耗时。

| 脚本                | 算法                                                                       | 耗时    | 状态 | 视频                                              |
| ------------------- | -------------------------------------------------------------------------- | ------- | ---- | ------------------------------------------------- |
| `microbert.py`      | 双向 Transformer 编码器（BERT），掩码语言建模                                  | 4m 34s  | 通过 | ![预览](../videos/previews/microbert.gif)          |
| `microconv.py`      | 卷积神经网络（CNN）——卷积核、池化与特征图                                       | 0m 31s  | 通过 | ![预览](../videos/previews/microconv.gif)          |
| `microdiffusion.py` | 在二维点云上的去噪扩散（Diffusion）                                            | 0m 41s  | 通过 | ![预览](../videos/previews/microdiffusion.gif)     |
| `microembedding.py` | 对比嵌入（Embedding）学习（InfoNCE）                                           | 0m 44s  | 通过 | ![预览](../videos/previews/microembedding.gif)     |
| `microgan.py`       | 生成对抗网络（GAN）——生成器与判别器的极小极大博弈                                 | 2m 02s  | 通过 | ![预览](../videos/previews/microgan.gif)           |
| `microgpt.py`       | 自回归语言模型（GPT），带标量自动微分                                            | 1m 41s  | 通过 | ![预览](../videos/previews/microgpt.gif)           |
| `microoptimizer.py` | 优化器对比——SGD vs. Momentum vs. RMSProp vs. Adam                            | 0m 34s  | 通过 | ![预览](../videos/previews/microoptimizer.gif)     |
| `microrag.py`       | 检索增强生成（RAG）（BM25 + MLP）                                             | 12m 30s | 通过 | ![预览](../videos/previews/microrag.gif)           |
| `micrornn.py`       | 原始 RNN vs. GRU——梯度消失与门控机制                                           | 18m 30s | 通过 | ![预览](../videos/previews/micrornn.gif)           |
| `microtokenizer.py` | 字节对编码（BPE）分词                                                         | 0m 12s  | 通过 | ![预览](../videos/previews/microtokenizer.gif)     |
| `microvae.py`       | 变分自编码器（VAE），带重参数化技巧                                              | 1m 31s  | 通过 | ![预览](../videos/previews/microvae.gif)           |

## 未来候选

以下算法是未来可能添加的候选。每个都需要满足项目约束（单文件、零依赖、可训练和推理、CPU 上 10 分钟内完成）。

| 算法         | 教学内容                                         | 备注                                         |
| ------------ | ----------------------------------------------- | -------------------------------------------- |
| **LSTM**     | 长短期记忆（LSTM）门控（3 个门 vs. GRU 的 2 个门） | 可扩展 micrornn.py 或独立实现                   |
| **Word2Vec** | 带负采样的 Skip-gram                              | 经典嵌入算法，比对比学习更简单                    |

## 学习路径

建议按以下顺序学习基础层的内容：

```plaintext
microtokenizer.py   → 文本如何变成数字
microembedding.py   → 语义如何变成几何
microgpt.py         → 序列如何变成预测
micrornn.py         → 注意力机制之前如何建模序列
microconv.py        → 滑动卷积核如何提取空间特征
microbert.py        → 双向上下文与自回归的区别
microrag.py         → 检索如何增强生成
microoptimizer.py   → 优化器选择如何影响收敛
microgan.py         → 两个网络如何通过对抗学习
microdiffusion.py   → 数据如何从噪声中涌现
microvae.py         → 如何学习压缩的生成式表示
```
