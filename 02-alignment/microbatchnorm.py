"""
通过在每个小批量内对激活值进行归一化，稳定训练过程并支持更深层的网络。
"""
# 参考文献：Ioffe & Szegedy，"Batch Normalization: Accelerating Deep Network Training
# by Reducing Internal Covariate Shift"（2015）。核心洞察：每一层的输入分布会随着前面各层
# 权重（Weight）在训练（Training）过程中的更新而发生偏移（"内部协变量偏移"）。对每层的激活值
# 进行归一化，使其具有零均值和单位方差，可以消除这种耦合，从而允许使用更高的
# 学习率（Learning Rate）并实现更快的收敛（Convergence）。

from __future__ import annotations

import math
import random
import time

random.seed(42)


# === 常量与超参数 ===

# 数据集
N_CLASSES = 5          # 同心环的数量
N_SAMPLES_PER_CLASS = 60   # 每个环的样本数（共 300 个 — 标量自动微分对每个样本的复杂度为 O(params²)）
NOISE_STD = 0.15       # 径向噪声（越大分类越困难）

# 架构 — 5 层 MLP，足够深以使 BN 产生效果
HIDDEN_DIM = 16        # 每个隐藏层的神经元数量（为标量自动微分的可行性保持较小）
N_HIDDEN_LAYERS = 5    # 梯度（Gradient）消失/爆炸问题变得明显的深度

# 训练（Training）
BATCH_SIZE = 16        # 小批量大小（BN 需要 ≥8 才能获得稳定的统计量）
LEARNING_RATE = 0.05   # SGD 学习率（BN 允许使用更高的学习率 — 这正是其意义所在）
NUM_EPOCHS = 15        # 训练轮次（Epoch）
BN_MOMENTUM = 0.1      # 运行统计量的指数移动平均衰减系数
BN_EPSILON = 1e-5       # 方差归一化中的数值稳定性常数


# === 合成数据生成 ===

# 同心环：每个类别是半径 r = class_idx + 1 的圆，并在半径上添加高斯噪声。
# 这构成了一个非线性可分的问题，需要多个层来解决 — 单个超平面无法分离嵌套的环。

def generate_rings(n_classes: int, n_per_class: int, noise: float) -> tuple[list[list[float]], list[int]]:
    """生成二维同心环数据集。

    每个环的半径与其类别索引成比例。样本均匀分布在圆上，并添加高斯径向噪声。
    结果是 n_classes 个嵌套的环形区域，需要非线性决策边界来分割。
    """
    xs: list[list[float]] = []
    ys: list[int] = []
    for cls in range(n_classes):
        radius = 1.0 + cls * 0.8  # 环的半径分别为 r=1.0, 1.8, 2.6, 3.4, 4.2
        for _ in range(n_per_class):
            angle = random.uniform(0, 2 * math.pi)
            r = radius + random.gauss(0, noise)
            xs.append([r * math.cos(angle), r * math.sin(angle)])
            ys.append(cls)
    return xs, ys


# === 标量自动微分引擎 ===

class Value:
    """支持反向模式自动微分的标量。详细文档参见 microgpt.py。"""
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data: float, children: tuple[Value, ...] = (), local_grads: tuple[float, ...] = ()):
        self.data = data
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, exponent: float) -> Value:
        return Value(self.data ** exponent, (self,), (exponent * self.data ** (exponent - 1),))

    def __neg__(self) -> Value:
        return self * -1

    def __radd__(self, other: float) -> Value:
        return self + other

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __rsub__(self, other: float) -> Value:
        return other + (-self)

    def __rmul__(self, other: float) -> Value:
        return self * other

    def __truediv__(self, other: Value | float) -> Value:
        return self * (other ** -1)

    def __rtruediv__(self, other: float) -> Value:
        return other * (self ** -1)

    def relu(self) -> Value:
        return Value(max(0.0, self.data), (self,), (float(self.data > 0),))

    def exp(self) -> Value:
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self) -> Value:
        return Value(math.log(self.data), (self,), (1.0 / self.data,))

    def backward(self) -> None:
        """通过拓扑排序和链式法则进行反向模式自动微分。"""
        topo: list[Value] = []
        visited: set[int] = set()

        def build_topo(v: Value) -> None:
            vid = id(v)
            if vid not in visited:
                visited.add(vid)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


# === 批归一化（Batch Normalization）层 ===

# 核心思想：在训练过程中，每个小批量提供了对激活值分布的均值和方差的估计。
# 我们使用这些批量统计量进行归一化，然后应用可学习的缩放（gamma）和偏移（beta），
# 使得该层在最优情况下可以恢复恒等变换。
#
# 为什么有效：没有 BN 时，一层的输出分布取决于所有前面层的权重。第 1 层中一个
# 微小的权重更新会级联传播到第 2-5 层，改变它们的输入分布。每一层都必须不断重新
# 适应一个移动的目标。BN 通过将输入分布固定为 N(0,1)（在可学习的 gamma/beta
# 调节下）来解耦各层。

class BatchNormLayer:
    """对小批量中单个特征维度进行批归一化。

    前向传播（训练模式）：
        mu_B = (1/m) * sum(x_i)
        var_B = (1/m) * sum((x_i - mu_B)^2)
        x_hat_i = (x_i - mu_B) / sqrt(var_B + epsilon)
        y_i = gamma * x_hat_i + beta

    前向传播（评估模式）：
        使用 running_mean 和 running_var 代替批量统计量。

    运行统计量更新：
        running_mean = (1 - momentum) * running_mean + momentum * mu_B
        running_var  = (1 - momentum) * running_var  + momentum * var_B
    """

    def __init__(self, n_features: int):
        # 可学习参数：gamma（缩放）和 beta（偏移）。
        # 初始化为 gamma=1、beta=0，使 BN 初始时近似于恒等变换
        #（仅归一化，不进行重缩放）。
        self.gamma: list[Value] = [Value(1.0) for _ in range(n_features)]
        self.beta: list[Value] = [Value(0.0) for _ in range(n_features)]

        # 评估模式的运行统计量 — 训练过程中批量统计量的指数移动平均。
        self.running_mean: list[float] = [0.0] * n_features
        self.running_var: list[float] = [1.0] * n_features

        self.n_features = n_features

    def forward(self, batch: list[list[Value]], training: bool = True) -> list[list[Value]]:
        """对小批量应用批归一化。

        参数：
            batch: m 个样本的列表，每个样本是 n_features 个 Value 节点的列表
            training: 为 True 时使用批量统计量；为 False 时使用运行统计量

        返回：
            与输入形状相同的归一化批量
        """
        m = len(batch)
        out: list[list[Value]] = [[] for _ in range(m)]

        # 在批量中对每个特征独立进行归一化。
        # 这种逐特征的归一化正是 BN 区别于对整个激活向量进行归一化（即层归一化 LayerNorm）的地方。
        for j in range(self.n_features):
            if training:
                # 计算批量均值：mu_B = (1/m) * sum_i(x_ij)
                batch_mean = sum(batch[i][j] for i in range(m)) * (1.0 / m)

                # 计算批量方差：var_B = (1/m) * sum_i((x_ij - mu_B)^2)
                # 按照原始论文使用总体方差（除以 1/m 而非 1/(m-1)）。
                batch_var = sum((batch[i][j] - batch_mean) ** 2 for i in range(m)) * (1.0 / m)

                # 更新评估模式的运行统计量。
                # 指数移动平均确保近期批次比较早的批次有更大的影响力，
                # 适应训练过程中的分布漂移。
                self.running_mean[j] = (1 - BN_MOMENTUM) * self.running_mean[j] + BN_MOMENTUM * batch_mean.data
                self.running_var[j] = (1 - BN_MOMENTUM) * self.running_var[j] + BN_MOMENTUM * batch_var.data

                # 归一化：x_hat = (x - mu) / sqrt(var + eps)
                # epsilon 防止在批量中所有输入相同（方差为 0）时发生除零错误。
                # 没有它，梯度会变成 inf。
                inv_std = (batch_var + BN_EPSILON) ** -0.5

                for i in range(m):
                    x_hat = (batch[i][j] - batch_mean) * inv_std
                    # 缩放和偏移：y = gamma * x_hat + beta
                    # 这些可学习参数让 BN 可以表示归一化输出的任意仿射变换。
                    # 如果 gamma = sqrt(var) 且 beta = mean，BN 就变成了恒等映射 —
                    # 因此 BN 从不减少表达能力。
                    y = self.gamma[j] * x_hat + self.beta[j]
                    out[i].append(y)
            else:
                # 评估模式：使用累积的运行统计量代替批量统计量。
                # 在测试时，我们可能只处理单个样本（m=1），此时批量统计量没有意义。
                # 运行统计量代表了训练数据的分布。
                inv_std_eval = (self.running_var[j] + BN_EPSILON) ** -0.5
                for i in range(m):
                    x_hat = (batch[i][j] - self.running_mean[j]) * inv_std_eval
                    y = self.gamma[j] * x_hat + self.beta[j]
                    out[i].append(y)

        return out

    def parameters(self) -> list[Value]:
        return self.gamma + self.beta


# === 模型定义 ===

# 架构：Input(2) → [Linear → BN → ReLU] × 5 → Linear → Output(N_CLASSES)
#
# 放置位置：BN 位于 Linear 和 ReLU 之间（Linear → BN → ReLU）。
# 这是原始论文的建议。线性层的输出是预激活值 — BN 在非线性之前对其进行归一化。
# 这一点很重要，因为 ReLU 会将负值置零：如果预激活值的分布向负方向漂移，
# 大多数神经元就会"死亡"。BN 将激活值居中到零附近，确保大约一半的神经元
# 能通过 ReLU 存活。

def make_layer_weights(n_in: int, n_out: int) -> list[list[Value]]:
    """Xavier/Glorot 初始化：std = sqrt(2 / (n_in + n_out))。

    保持方差在各层之间大致恒定，防止前向传播中的爆炸或消失。
    没有这一机制，5 层 MLP 的激活值要么会爆炸（权重过大时），
    要么会衰减到零（权重过小时）。BN 可以缓解这一问题，但良好的初始化仍有帮助。
    """
    std = math.sqrt(2.0 / (n_in + n_out))
    return [[Value(random.gauss(0, std)) for _ in range(n_in)] for _ in range(n_out)]


def make_bias(n: int) -> list[Value]:
    return [Value(0.0) for _ in range(n)]


class MLP:
    """带有可选批归一化的 5 层 MLP。"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, n_layers: int, use_bn: bool):
        self.use_bn = use_bn
        self.weights: list[list[list[Value]]] = []
        self.biases: list[list[Value]] = []
        self.bn_layers: list[BatchNormLayer] = []

        # 构建隐藏层
        dims = [input_dim] + [hidden_dim] * n_layers + [output_dim]
        for i in range(len(dims) - 1):
            self.weights.append(make_layer_weights(dims[i], dims[i + 1]))
            self.biases.append(make_bias(dims[i + 1]))
            # BN 仅用于隐藏层（不用于输出层）
            if use_bn and i < len(dims) - 2:
                self.bn_layers.append(BatchNormLayer(dims[i + 1]))

    def forward(self, batch: list[list[Value]], training: bool = True) -> list[list[Value]]:
        """对一个批量的输入进行前向传播。training 参数控制 BN 的行为。"""
        n_hidden = len(self.weights) - 1  # 除输出层外的所有层

        for layer_idx in range(len(self.weights)):
            w = self.weights[layer_idx]
            b = self.biases[layer_idx]

            # 线性变换：对批量中的每个样本执行 y = Wx + b
            batch = [
                [sum(w[j][k] * x[k] for k in range(len(x))) + b[j] for j in range(len(w))]
                for x in batch
            ]

            # 隐藏层应用 BN（如果启用）+ ReLU；输出层是原始 logits
            if layer_idx < n_hidden:
                if self.use_bn:
                    batch = self.bn_layers[layer_idx].forward(batch, training=training)
                batch = [[v.relu() for v in sample] for sample in batch]

        return batch

    def parameters(self) -> list[Value]:
        params: list[Value] = []
        for w, b in zip(self.weights, self.biases):
            for row in w:
                params.extend(row)
            params.extend(b)
        if self.use_bn:
            for bn in self.bn_layers:
                params.extend(bn.parameters())
        return params


# === 损失函数与准确率 ===

def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax：在求 exp 之前减去最大值以防止溢出。"""
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def cross_entropy_loss(logits_batch: list[list[Value]], targets: list[int]) -> Value:
    """批量上的平均交叉熵损失。

    Loss = -(1/m) * sum_i log(softmax(logits_i)[target_i])
    """
    m = len(logits_batch)
    total_loss = Value(0.0)
    for logits, target in zip(logits_batch, targets):
        probs = softmax(logits)
        # 截断以防止 log(0)
        p = probs[target]
        clamped = max(p.data, 1e-10)
        log_p = Value(math.log(clamped), (p,), (1.0 / clamped,))
        total_loss = total_loss + (-log_p)
    return total_loss * (1.0 / m)


def accuracy(logits_batch: list[list[Value]], targets: list[int]) -> float:
    """分类准确率：正确预测的比例。"""
    correct = 0
    for logits, target in zip(logits_batch, targets):
        pred = max(range(len(logits)), key=lambda k: logits[k].data)
        if pred == target:
            correct += 1
    return correct / len(targets)


# === 训练 ===

def train_model(
    model: MLP,
    x_train: list[list[float]],
    y_train: list[int],
    num_epochs: int,
    batch_size: int,
    lr: float,
    label: str,
) -> list[tuple[float, float]]:
    """使用 SGD + 学习率衰减训练模型，返回每个轮次的 (loss, accuracy) 历史记录。"""
    params = model.parameters()
    history: list[tuple[float, float]] = []
    n = len(x_train)
    indices = list(range(n))

    for epoch in range(num_epochs):
        random.shuffle(indices)
        epoch_loss = 0.0
        epoch_correct = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_idx = indices[start:end]
            m = len(batch_idx)

            # 跳过过小的批量，因为其 BN 统计量没有意义。
            # 当 m=1 时，批量方差始终为 0，使得归一化退化。
            if m < 4:
                continue

            # 将原始浮点数转换为 Value 节点以进行自动微分追踪
            x_batch = [[Value(x_train[i][d]) for d in range(len(x_train[i]))] for i in batch_idx]
            y_batch = [y_train[i] for i in batch_idx]

            # 前向传播（训练模式 — BN 使用批量统计量）
            logits = model.forward(x_batch, training=True)

            # 计算损失
            loss = cross_entropy_loss(logits, y_batch)

            # 反向传播（Backpropagation）
            loss.backward()

            # SGD 更新，带线性学习率衰减
            lr_t = lr * (1.0 - epoch / num_epochs)
            for p in params:
                p.data -= lr_t * p.grad
                p.grad = 0.0

            # 统计跟踪
            epoch_loss += loss.data * m
            for logit_vec, target in zip(logits, y_batch):
                pred = max(range(len(logit_vec)), key=lambda k: logit_vec[k].data)
                if pred == target:
                    epoch_correct += 1

        avg_loss = epoch_loss / n
        avg_acc = epoch_correct / n
        history.append((avg_loss, avg_acc))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  [{label}] 轮次 {epoch + 1:>3}/{num_epochs} | 损失: {avg_loss:.4f} | 准确率: {avg_acc:.3f}")

    return history


# === 评估模式演示 ===

def eval_model(model: MLP, x_data: list[list[float]], y_data: list[int]) -> float:
    """在推理（Inference）模式下评估模型准确率（BN 使用运行统计量）。"""
    x_batch = [[Value(x_data[i][d]) for d in range(len(x_data[i]))] for i in range(len(x_data))]
    logits = model.forward(x_batch, training=False)
    return accuracy(logits, y_data)


# === 层归一化（Layer Normalization）（对比实验） ===

# BN 对每个特征在批量维度上归一化：统计量跨样本、按特征计算
# LN 对每个样本在特征维度上归一化：统计量跨特征、按样本计算
# Transformer 使用 LN 是因为不同的 Token 位置具有不同的语义角色，
# 跨位置的批量统计量没有意义。CNN 使用 BN 是因为空间特征
#（如边缘检测器）在不同样本间具有一致的含义。

def layer_norm_forward(x: list[Value], gamma: list[Value], beta: list[Value]) -> list[Value]:
    """层归一化：x_hat_j = (x_j - mu) / sqrt(var + eps), y_j = gamma_j * x_hat_j + beta_j"""
    n = len(x)
    mean = sum(x) * (1.0 / n)
    var = sum((xi - mean) ** 2 for xi in x) * (1.0 / n)
    inv_std = (var + BN_EPSILON) ** -0.5
    return [gamma[j] * (x[j] - mean) * inv_std + beta[j] for j in range(n)]


# === 主程序 ===

if __name__ == "__main__":
    print("=" * 65)
    print("  批归一化（Batch Normalization）：稳定深度网络训练")
    print("=" * 65)

    # --- 生成数据集 ---
    print(f"\n生成同心环数据集：{N_CLASSES} 个类别，"
          f"每类 {N_SAMPLES_PER_CLASS} 个样本")
    x_all, y_all = generate_rings(N_CLASSES, N_SAMPLES_PER_CLASS, NOISE_STD)
    n_total = len(x_all)

    # 训练/测试集划分（80/20）
    split = int(0.8 * n_total)
    perm = list(range(n_total))
    random.shuffle(perm)
    train_idx, test_idx = perm[:split], perm[split:]
    x_train = [x_all[i] for i in train_idx]
    y_train = [y_all[i] for i in train_idx]
    x_test = [x_all[i] for i in test_idx]
    y_test = [y_all[i] for i in test_idx]
    print(f"训练集：{len(x_train)}，测试集：{len(x_test)}")

    # --- 不使用批归一化进行训练 ---
    print(f"\n{'─' * 65}")
    print("训练 5 层 MLP（不使用批归一化）")
    print(f"{'─' * 65}")
    random.seed(42)  # 重置随机种子以进行公平比较
    model_no_bn = MLP(2, HIDDEN_DIM, N_CLASSES, N_HIDDEN_LAYERS, use_bn=False)
    t0 = time.time()
    history_no_bn = train_model(model_no_bn, x_train, y_train, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE, "无 BN")
    time_no_bn = time.time() - t0

    # --- 使用批归一化进行训练 ---
    print(f"\n{'─' * 65}")
    print("训练 5 层 MLP（使用批归一化）")
    print(f"{'─' * 65}")
    random.seed(42)  # 相同的初始化以进行公平比较
    model_bn = MLP(2, HIDDEN_DIM, N_CLASSES, N_HIDDEN_LAYERS, use_bn=True)
    t0 = time.time()
    history_bn = train_model(model_bn, x_train, y_train, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE, "BN")
    time_bn = time.time() - t0

    # --- 在测试集上评估 ---
    print(f"\n{'─' * 65}")
    print("评估（测试集，推理模式）")
    print(f"{'─' * 65}")
    test_acc_no_bn = eval_model(model_no_bn, x_test, y_test)
    test_acc_bn = eval_model(model_bn, x_test, y_test)

    # --- 层归一化对比 ---
    # 简要演示：对单个隐藏层的输出应用层归一化，
    # 展示 API 差异以及何时应优先使用 LN 而非 BN。
    print(f"\n{'─' * 65}")
    print("层归一化（Layer Normalization）（单样本对比）")
    print(f"{'─' * 65}")
    ln_gamma = [Value(1.0) for _ in range(HIDDEN_DIM)]
    ln_beta = [Value(0.0) for _ in range(HIDDEN_DIM)]
    sample_input = [Value(random.gauss(0, 2.0)) for _ in range(HIDDEN_DIM)]
    ln_output = layer_norm_forward(sample_input, ln_gamma, ln_beta)

    # 验证归一化效果：输出应具有接近零的均值和接近单位的方差
    ln_mean = sum(v.data for v in ln_output) / HIDDEN_DIM
    ln_var = sum((v.data - ln_mean) ** 2 for v in ln_output) / HIDDEN_DIM
    print(f"  输入  均值: {sum(v.data for v in sample_input) / HIDDEN_DIM:+.4f}, "
          f"方差: {sum((v.data - sum(v2.data for v2 in sample_input) / HIDDEN_DIM) ** 2 for v in sample_input) / HIDDEN_DIM:.4f}")
    print(f"  输出  均值: {ln_mean:+.4f}, 方差: {ln_var:.4f}")
    print("  层归一化在特征维度上进行归一化（不依赖批量）。")
    print("  用于 Transformer 中，因为跨 Token 的批量统计量没有语义意义。")

    # === 结果与对比表 ===
    print(f"\n{'=' * 65}")
    print("  结果总结")
    print(f"{'=' * 65}")
    print(f"\n  架构：{N_HIDDEN_LAYERS} 层 MLP，hidden_dim={HIDDEN_DIM}，"
          f"{N_CLASSES} 类分类")
    print(f"  数据集：同心环，{n_total} 个样本（训练集={len(x_train)}，测试集={len(x_test)}）")
    print(f"  训练：{NUM_EPOCHS} 个轮次，batch_size={BATCH_SIZE}，lr={LEARNING_RATE}")
    print()
    print(f"  {'指标':<30} {'无 BN':>12} {'有 BN':>12}")
    print(f"  {'─' * 54}")
    print(f"  {'最终训练损失':<30} {history_no_bn[-1][0]:>12.4f} {history_bn[-1][0]:>12.4f}")
    print(f"  {'最终训练准确率':<30} {history_no_bn[-1][1]:>11.1%} {history_bn[-1][1]:>11.1%}")
    print(f"  {'测试准确率':<30} {test_acc_no_bn:>11.1%} {test_acc_bn:>11.1%}")
    print(f"  {'训练时间 (s)':<30} {time_no_bn:>12.1f} {time_bn:>12.1f}")
    print(f"  {'参数数量':<30} {len(model_no_bn.parameters()):>12,} {len(model_bn.parameters()):>12,}")

    # 展示收敛轨迹
    print(f"\n  收敛轨迹（各轮次准确率）：")
    print(f"  {'轮次':<8} {'无 BN':>12} {'有 BN':>12}")
    print(f"  {'─' * 32}")
    for ep in [0, 2, 4, 7, 9, 12, min(14, NUM_EPOCHS - 1)]:
        if ep < len(history_no_bn):
            print(f"  {ep + 1:<8} {history_no_bn[ep][1]:>11.1%} {history_bn[ep][1]:>11.1%}")

    # 提示：生产系统中的不同做法
    print(f"\n{'─' * 65}")
    print("  生产环境注意事项：")
    print("  - BN 是 CNN（ResNet、EfficientNet）中的标准做法，但不用于 Transformer。")
    print("  - Transformer 使用层归一化，因为不同 Token 位置具有不同的语义角色；")
    print("    跨位置的批量统计量在语义上没有意义。")
    print("  - BN 对批大小的依赖是一个缺陷：小批量会产生噪声较大的统计量，")
    print("    且训练和推理之间的批大小会发生变化。")
    print("  - GroupNorm 和 InstanceNorm 是避免批量依赖的替代方案。")
    print("  - 分布式训练中需要跨 GPU 的同步 BN，以获得")
    print("    整个有效批量上一致的统计量。")
    print(f"{'─' * 65}")
